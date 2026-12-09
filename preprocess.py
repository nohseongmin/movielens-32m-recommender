"""별점 필터링, 사용자 70:30 분할, 사용자당 정답 한 편 분리, 이웃 입력 계산."""
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

MIN_RATINGS = 20
NEIGHBOR_COUNT = 10
POSITIVE_RATING = 4.0
TRAIN_FRACTION = 0.70
SEED = 42
HISTORY_START = "2000-01-01"
BATCH_SIZE = 32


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


def prepare_data(ratings_file, workers):
    """학습·테스트의 입력 행, 실제 고평가 여부, 두 그룹의 행 번호를 돌려준다."""
    if workers < 1:
        raise ValueError("workers must be positive")
    users, observed = load_ratings(ratings_file)
    rng = np.random.default_rng(SEED)
    train = np.sort(rng.permutation(len(users))[:int(len(users) * TRAIN_FRACTION)])
    test = np.setdiff1d(np.arange(len(users)), train)
    # 각 사용자의 정답 별점을 지운 뒤 공개 기록으로 입력을 계산한다.
    held = observed.indptr[:-1] + rng.integers(np.diff(observed.indptr))
    movie = observed.indices[held].copy()
    stars = observed.data[held] / 2
    truth = stars >= POSITIVE_RATING
    observed.data[held] = 0
    observed.eliminate_zeros()
    assert not observed[np.arange(len(users)), movie].sum()

    # 영화 평판과 이웃의 별점은 학습 그룹에 남겨 둔 기록에서만 구한다.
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
    return features, truth, train, test
