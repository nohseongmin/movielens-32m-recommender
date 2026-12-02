"""Observation-only rating features and full-catalog recommendation."""
import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def build_context(observed, movies, config):
    users = np.sort(observed.userId.unique())
    catalog = np.sort(observed.movieId.unique())
    user_index, movie_index = pd.Index(users), pd.Index(catalog)
    ratings = csr_matrix((observed.rating.to_numpy(),
                          (user_index.get_indexer(observed.userId), movie_index.get_indexer(observed.movieId))),
                         shape=(len(users), len(catalog)), dtype=np.float32)
    liked = (ratings >= config["positive_threshold"]).astype(np.float32)
    user_count = np.diff(ratings.indptr).astype(np.float32)
    movie_count = np.asarray((ratings > 0).sum(axis=0)).ravel().astype(np.float32)
    user_mean = np.asarray(ratings.sum(axis=1)).ravel() / user_count
    movie_mean = np.asarray(ratings.sum(axis=0)).ravel() / movie_count
    items = movies.set_index("movieId").loc[catalog]
    genre_frame = items.genres.str.get_dummies(sep="|").sort_index(axis=1)
    return {"config": config, "users": users, "catalog": catalog, "user_index": user_index,
            "movie_index": movie_index, "ratings": ratings, "liked": liked,
            "rated": (ratings > 0).astype(np.float32),
            "liked_sizes": np.asarray(liked.sum(axis=1)).ravel(),
            "user_count": user_count, "user_mean": user_mean,
            "movie_count": movie_count, "movie_mean": movie_mean,
            "popularity": np.asarray(liked.sum(axis=0)).ravel(),
            "items": items, "genre_matrix": genre_frame.to_numpy(dtype=np.float32),
            "base_features": ["user_count", "user_mean", "movie_count", "movie_mean", *genre_frame.columns],
            "relation_features": ["neighbor_mean", "neighbor_count", "no_evidence"],
            "relation_cache": {}}


def neighbor_weights(context, user_id):
    row = context["user_index"].get_indexer([user_id])[0]
    if row < 0:
        raise ValueError("User has no observation history.")
    intersections = (context["liked"][row] @ context["liked"].T).toarray().ravel()
    unions = context["liked_sizes"][row] + context["liked_sizes"] - intersections
    similarity = np.divide(intersections, unions, out=np.zeros(len(unions), dtype=np.float64), where=unions > 0)
    similarity[row] = 0
    top = np.argsort(-similarity, kind="stable")[:context["config"]["neighbors"]]
    top = top[similarity[top] > 0]
    return csr_matrix((similarity[top], (np.zeros(len(top), dtype=int), top)),
                      shape=(1, len(context["users"])))


def relation_for_user(context, user_id):
    if user_id not in context["relation_cache"]:
        weights = neighbor_weights(context, user_id)
        numerator = (weights @ context["ratings"]).tocsr()
        denominator = (weights @ context["rated"]).tocsr()
        count = ((weights > 0).astype(np.float32) @ context["rated"]).tocsr()
        context["relation_cache"][user_id] = (numerator, denominator, count)
    return context["relation_cache"][user_id]


def pair_features(context, pairs):
    row = context["user_index"].get_indexer(pairs.userId)
    col = context["movie_index"].get_indexer(pairs.movieId)
    if (row < 0).any() or (col < 0).any():
        raise ValueError("Features require observed users and catalog movies.")
    base = np.column_stack((context["user_count"][row], context["user_mean"][row],
                            context["movie_count"][col], context["movie_mean"][col],
                            context["genre_matrix"][col])).astype(np.float32)
    relation = np.empty((len(pairs), 3), dtype=np.float32)
    for user_id, positions in pairs.groupby("userId", sort=True).indices.items():
        numerator, denominator, count = relation_for_user(context, int(user_id))
        indices = col[positions]
        den = denominator[:, indices].toarray().ravel()
        num = numerator[:, indices].toarray().ravel()
        counts = count[:, indices].toarray().ravel()
        mean = np.divide(num, den, out=context["movie_mean"][indices].copy(), where=den > 0)
        relation[positions] = np.column_stack((mean, counts, counts == 0))
    features = np.column_stack((base, relation))
    if not np.isfinite(features).all() or not ((relation[:, 0] >= .49999) & (relation[:, 0] <= 5.00001)).all():
        raise ValueError("Invalid feature values.")
    return features


def catalog_features(context, user_id):
    row = context["user_index"].get_indexer([user_id])[0]
    if row < 0 or context["user_count"][row] < context["config"]["minimum_observation_ratings"]:
        raise ValueError("Recommendation requires the configured minimum observation history.")
    numerator, denominator, count = relation_for_user(context, int(user_id))
    den, counts = denominator.toarray().ravel(), count.toarray().ravel()
    mean = np.divide(numerator.toarray().ravel(), den, out=context["movie_mean"].copy(), where=den > 0)
    base = np.column_stack((np.full(len(den), context["user_count"][row]),
                            np.full(len(den), context["user_mean"][row]), context["movie_count"],
                            context["movie_mean"], context["genre_matrix"]))
    return np.column_stack((base, mean, counts, counts == 0)).astype(np.float32)


def rank_full_catalog(context, models, request):
    """Score every catalog item; exclude all already-rated items before sorting."""
    users, seen = request["users"], request["seen"]
    k = context["config"]["recommendation_k"]
    base_count = len(context["base_features"])
    batch_size = context["config"]["prediction_batch_users"]
    rows = []
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        matrices = [catalog_features(context, int(user)) for user in batch]
        matrix = np.vstack(matrices)
        scores = {}
        for name, model in models.items():
            scores[name] = (np.tile(context["popularity"], len(batch)) if name == "popular" else
                            model.predict_proba(matrix[:, :base_count] if name.startswith("A") else matrix)[:, 1])
        for offset, user_id in enumerate(batch):
            excluded = seen.get(int(user_id), set())
            allowed = np.array([int(movie) not in excluded for movie in context["catalog"]])
            candidates = context["catalog"][allowed]
            evidence_count = int((matrices[offset][allowed, -2] > 0).sum())
            if len(candidates) < k:
                raise ValueError("Fewer than K unseen candidates.")
            for name, values in scores.items():
                user_scores = values[offset * len(allowed):(offset + 1) * len(allowed)][allowed]
                # Stable sorting preserves ascending movieId at equal scores.
                top = np.argsort(-user_scores, kind="stable")[:k]
                rows.extend({"model": name, "userId": int(user_id), "rank": rank,
                             "movieId": int(candidates[index]), "score": float(user_scores[index]),
                             "candidate_count": len(candidates), "candidates_with_neighbor_evidence": evidence_count,
                             "candidate_neighbor_coverage": evidence_count / len(candidates)} for rank, index in enumerate(top, 1))
        if start == 0 or start // batch_size % 10 == 0:
            logging.info("Ranked %s/%s users for %s", min(start + batch_size, len(users)), len(users), list(models))
    return pd.DataFrame(rows)


def recommend(bundle, user_id):
    """Reproduce the selected model's top 10 at the held-out test cutoff."""
    request = {"users": np.array([int(user_id)]), "seen": bundle["seen_test"]}
    ranked = rank_full_catalog(bundle["context"], bundle["models"], request)
    return ranked.join(bundle["context"]["items"][["title", "genres"]], on="movieId")
