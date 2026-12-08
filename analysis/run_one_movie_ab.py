"""One held-out rated film per person, with matched logistic models A and B."""
import argparse
import logging
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_RATINGS = 20
NEIGHBOR_COUNT = 10
POSITIVE_RATING = 4.0
TRAIN_FRACTION = 0.70
SEED = 42
HISTORY_START = "2000-01-01"
BATCH_SIZE = 32
LOGISTIC_C = 1.0
SOLVER = "lbfgs"
MAX_ITERATIONS = 1000
CLASS_THRESHOLD = 0.5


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


def run(ratings_file, output, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    output.mkdir(parents=True, exist_ok=False)
    users, observed = load_ratings(ratings_file)
    rng = np.random.default_rng(SEED)
    train = np.sort(rng.permutation(len(users))[:int(len(users) * TRAIN_FRACTION)])
    test = np.setdiff1d(np.arange(len(users)), train)
    held = observed.indptr[:-1] + rng.integers(np.diff(observed.indptr))
    movie = observed.indices[held].copy()
    stars = observed.data[held] / 2
    truth = stars >= POSITIVE_RATING
    observed.data[held] = 0
    observed.eliminate_zeros()
    assert not observed[np.arange(len(users)), movie].sum()

    reference = observed[train]
    counts = np.bincount(reference.indices, minlength=observed.shape[1])
    sums = np.bincount(reference.indices, weights=reference.data / 2, minlength=len(counts))
    means = np.full(len(counts), sums.sum() / counts.sum())
    np.divide(sums, counts, out=means, where=counts > 0)
    liked = observed.copy()
    liked.data = (liked.data >= 2 * POSITIVE_RATING).astype(np.int32)
    liked.eliminate_zeros()
    inverse = liked[train].T.tocsr()
    logging.info("Computing exact neighbors for %d people", len(users))

    def votes(batch):
        selected = nearest_votes(liked[batch] @ inverse, batch, train)
        local = np.repeat(np.arange(len(batch)), np.diff(selected.indptr))
        assert np.all(batch[local] != train[selected.indices])
        values = np.asarray(reference[selected.indices, movie[batch[local]]]).ravel()
        rated = np.bincount(local[values > 0], minlength=len(batch))
        positive = np.bincount(local[values >= 2 * POSITIVE_RATING], minlength=len(batch))
        return rated, positive

    rows = np.arange(len(users))
    blocks = [rows[i:i+BATCH_SIZE] for i in range(0, len(users), BATCH_SIZE)]
    features = pd.DataFrame({"movie_mean": means[movie], "movie_count": counts[movie]})
    totals = np.empty((len(users), 2), dtype=int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (batch, result) in enumerate(zip(blocks, pool.map(votes, blocks))):
            totals[batch] = np.column_stack(result)
            if i % 1000 == 0:
                logging.info("Finished %d of %d people", batch[-1] + 1, len(users))
    assert ((totals[:, 1] <= totals[:, 0]) & (totals[:, 0] <= NEIGHBOR_COUNT)).all()
    features[["neighbor_rated", "neighbor_liked"]] = totals
    output_rows = features.iloc[test].copy()
    output_rows.insert(0, "userId", users[test])
    output_rows.insert(1, "movieId", movie[test])
    output_rows["actual_rating"] = stars[test]
    results = []
    coefficients = []
    for name, columns in [("A", ["movie_mean", "movie_count"]), ("B", list(features.columns))]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=LOGISTIC_C,
                              solver=SOLVER, max_iter=MAX_ITERATIONS))
        model.fit(features.iloc[train][columns], truth[train])
        slopes = model.named_steps["logisticregression"].coef_[0]
        coefficients.extend({"model": name, "feature": feature, "coefficient": float(slope)}
                            for feature, slope in zip(columns, slopes, strict=True))
        prob = model.predict_proba(features.iloc[test][columns])[:, 1]
        correct = (prob >= CLASS_THRESHOLD) == truth[test]
        output_rows[name + "_probability"] = prob
        output_rows[name + "_correct"] = correct
        results.append({"model":name, "correct":int(correct.sum()), "total":len(test),
                        "accuracy_percent":100 * correct.mean()})
    assert output_rows.userId.is_unique and len(output_rows) == len(test)
    save_csv(output_rows, output / "predictions.csv")
    save_csv(pd.DataFrame(coefficients), output / "coefficients.csv")
    save_csv(pd.DataFrame(results), output / "metrics.csv")
    save_json({"training_users":len(train), "test_users":len(test), "seed":SEED,
               "test_positives":int(truth[test].sum()), "unseen_test_movies_cases":int((counts[movie[test]] == 0).sum()),
               "only_A_correct":int((output_rows.A_correct & ~output_rows.B_correct).sum()),
               "only_B_correct":int((~output_rows.A_correct & output_rows.B_correct).sum())}, output / "design.json")
    logging.info("%s", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.ratings, args.output, args.workers)
