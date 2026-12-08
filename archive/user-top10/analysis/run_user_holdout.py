"""Evaluate popularity and learned neighbor votes on hidden, rated films of unseen users."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

NEIGHBOR_COUNT = 10
POSITIVE_RATING = 4.0
SEED = 42
HISTORY_START = "2000-01-01"

MIN_RATINGS = 20
PROFILE_SIZE = 5
TRAIN_FRACTION = 0.70
BATCH_SIZE = 32
TOP_K = 10


def save_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def load_ratings(path):
    lower = int(pd.Timestamp(HISTORY_START, tz="UTC").timestamp())
    chunks = []
    for frame in pd.read_csv(path, chunksize=500_000, dtype={"userId": "int32", "movieId": "int32",
                             "timestamp": "int64", "rating": "float32"}):
        chunks.append(frame.loc[frame.timestamp >= lower, ["userId", "movieId", "rating"]])
    frame = pd.concat(chunks, ignore_index=True)
    del chunks
    users = np.flatnonzero(np.bincount(frame.userId) >= MIN_RATINGS)
    frame = frame[frame.userId.isin(users)]
    rows = np.searchsorted(users, frame.userId.to_numpy()).astype("int32")
    half_stars = (frame.rating.to_numpy() * 2).astype("uint8")
    ratings = csr_matrix((half_stars, (rows, frame.movieId.to_numpy())),
                         shape=(len(users), int(frame.movieId.max()) + 1))
    assert ratings.nnz == len(frame) and ratings.data.min() >= 1 and ratings.data.max() <= 10
    return users, ratings


def make_profiles(ratings, rng):
    profile = np.zeros(ratings.nnz, dtype=bool)
    films = np.empty((ratings.shape[0], PROFILE_SIZE), dtype="int32")
    for row, (start, end) in enumerate(zip(ratings.indptr[:-1], ratings.indptr[1:])):
        pos = start + rng.choice(end - start, PROFILE_SIZE, replace=False)
        profile[pos] = True
        films[row] = ratings.indices[pos]
    queries = ratings.copy()
    queries.data = (profile & (ratings.data >= 2 * POSITIVE_RATING)).astype("int32")
    queries.eliminate_zeros()
    return profile, films, queries


def nearest_votes(overlap, row_indices, reference_rows):
    selectors, lengths = [], []
    for i, source_row in enumerate(row_indices):
        start, end = overlap.indptr[i:i + 2]
        ids, shared = overlap.indices[start:end], overlap.data[start:end]
        keep = reference_rows[ids] != source_row
        ids, shared = ids[keep], shared[keep]
        if len(ids) > NEIGHBOR_COUNT:
            boundary = np.partition(shared, -NEIGHBOR_COUNT)[-NEIGHBOR_COUNT]
            above = ids[shared > boundary]
            ties = ids[shared == boundary]
            needed = NEIGHBOR_COUNT - len(above)
            ids = np.concatenate((above, np.partition(ties, needed - 1)[:needed]))
        selectors.append(ids)
        lengths.append(len(ids))
    indices = np.concatenate(selectors)
    return csr_matrix((np.ones(len(indices), dtype="uint8"), indices, np.r_[0, np.cumsum(lengths)]),
                      shape=(len(row_indices), len(reference_rows)))


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.csv").exists():
        raise FileExistsError("Choose a fresh output directory.")
    users, ratings = load_ratings(args.ratings)
    rng = np.random.default_rng(SEED)
    train = np.sort(rng.permutation(len(users))[:int(len(users) * TRAIN_FRACTION)])
    test = np.setdiff1d(np.arange(len(users)), train)
    assert not np.intersect1d(train, test).size
    profile, films, queries = make_profiles(ratings, rng)
    manifest = pd.DataFrame(films, columns=[f"profile_movie_{i+1}" for i in range(PROFILE_SIZE)])
    manifest.insert(0, "group", np.where(np.isin(np.arange(len(users)), train), "train", "test"))
    manifest.insert(0, "userId", users)
    save_csv(manifest, out / "split_and_profiles.csv")
    seen = ratings[train].copy()
    liked = seen.copy()
    seen.data[:] = 1
    liked.data = (liked.data >= 2 * POSITIVE_RATING).astype("uint8")
    liked.eliminate_zeros()
    popularity = np.bincount(liked.indices, minlength=ratings.shape[1])
    inverse = liked.T.tocsr().astype("int32")
    width = NEIGHBOR_COUNT + 1
    bins = np.zeros(width * width * 2, dtype="int64")
    print(f"Eligible {len(users):,}, train {len(train):,}, test {len(test):,}", flush=True)
    totals = np.zeros(2, dtype="int64")
    user_hits = np.zeros(2, dtype="int64")
    all_candidates = candidate_hits = no_positive_profiles = 0
    paired = np.zeros(3, dtype="int64")
    for group, rows in (("train", train), ("test", test)):
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]
            selected = nearest_votes(queries[batch] @ inverse, batch, train)
            n_votes, n_likes = selected @ seen, selected @ liked
            lengths = np.diff(ratings.indptr)[batch] - PROFILE_SIZE
            parts = [np.arange(ratings.indptr[u], ratings.indptr[u + 1]) for u in batch]
            positions = np.concatenate(parts)
            positions = positions[~profile[positions]]
            movie = ratings.indices[positions]
            local = np.repeat(np.arange(len(batch)), lengths)
            votes = np.asarray(n_votes[local, movie]).ravel().astype("int32")
            likes = np.asarray(n_likes[local, movie]).ravel().astype("int32")
            assert len(positions) == lengths.sum() and (likes <= votes).all() and votes.max() <= NEIGHBOR_COUNT
            target = ratings.data[positions] >= 2 * POSITIVE_RATING
            key = votes * width + likes
            if group == "train":
                bins += np.bincount(2 * key + target, minlength=len(bins))
            else:
                assert lengths.min() > TOP_K
                all_candidates += len(movie)
                candidate_hits += int(target.sum())
                no_positive_profiles += int((np.diff(queries.indptr)[batch] == 0).sum())
                predictions = probability[key]
                offset = 0
                records = []
                for u, length in zip(batch, lengths):
                    block = slice(offset, offset + length)
                    ids = movie[block]
                    pop = popularity[ids]
                    order_a = np.lexsort((ids, -pop))[:TOP_K]
                    order_b = np.lexsort((ids, -pop, -predictions[block]))[:TOP_K]
                    hit_pair = []
                    for j, order in enumerate((order_a, order_b)):
                        picked = order + offset
                        hits = int(target[picked].sum())
                        hit_pair.append(hits)
                        totals[j] += hits
                        user_hits[j] += hits > 0
                        records.append(np.column_stack((np.full(TOP_K, users[u]), np.full(TOP_K, j),
                            np.arange(1, TOP_K+1), movie[picked], ratings.data[positions[picked]] / 2,
                            votes[picked], likes[picked])))
                    paired[int(np.sign(hit_pair[1] - hit_pair[0])) + 1] += 1
                    offset += length
                rec = pd.DataFrame(np.vstack(records), columns=["userId","method","rank","movieId","actual_rating",
                                                               "neighbors_rated","neighbors_liked"])
                for col in rec.columns.difference(["actual_rating"]):
                    rec[col] = rec[col].astype("int32")
                rec["method"] = rec.method.map({0:"popularity",1:"neighbor"})
                rec.to_csv(out / "recommendations.csv", mode="w" if start == 0 else "a",header=start == 0,index=False)
            if start % (BATCH_SIZE * 500) == 0:
                print(f"{group}: {start:,}/{len(rows):,}", flush=True)
        if group == "train":
            assert bins.sum() == (np.diff(ratings.indptr)[train] - PROFILE_SIZE).sum()
            # Identical (vote counts, label) rows have identical likelihood terms.
            nonempty = np.flatnonzero(bins)
            pattern = nonempty // 2
            fit = LogisticRegression(solver="lbfgs", C=1.0,
                                     tol=1e-9, max_iter=1000)
            fit.fit(np.column_stack((pattern // width, pattern % width)), nonempty % 2,
                    sample_weight=bins[nonempty])
            assert fit.n_iter_[0] < fit.max_iter
            grid = np.arange(width * width)
            probability = fit.predict_proba(np.column_stack((grid // width, grid % width)))[:, 1]
    metrics = pd.DataFrame({"method":["popularity","neighbor"],"test_users":len(test),
                            "recommendations":len(test)*TOP_K,"hits":totals,
                            "hit_percent":100*totals/(len(test)*TOP_K),"users_with_hit":user_hits,
                            "user_hit_percent":100*user_hits/len(test)})
    save_csv(metrics, out / "metrics.csv")
    save_json({"history_start":HISTORY_START, "seed":SEED, "train_fraction":TRAIN_FRACTION,
               "min_ratings":MIN_RATINGS,"profile_size":PROFILE_SIZE,"neighbors":NEIGHBOR_COUNT,"top_k":TOP_K,
               "hit_threshold":POSITIVE_RATING,"training_users":len(train),"test_users":len(test),
               "training_labels":int(bins.sum()),"test_candidates":all_candidates,"candidate_positives":candidate_hits,
               "no_positive_profile_test_users":no_positive_profiles,"neighbor_fewer_equal_more_users":paired.tolist(),
               "fit_input":["neighbor_rated_count","neighbor_positive_count"],"coefficients":fit.coef_[0].tolist(),
               "intercept":float(fit.intercept_[0]),"tie_break":"training popularity, then movieId"},out/"design.json")
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
