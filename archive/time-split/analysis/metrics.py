"""Explicit-rating classification and user-macro top-K evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y, score, threshold):
    prediction = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"n": len(y), "accuracy": float(accuracy_score(y, prediction)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def rank_metrics(ranked, future, config):
    k, like = config["recommendation_k"], config["positive_threshold"]
    positive = future.loc[future.rating >= like].groupby("userId").movieId.agg(set).to_dict()
    actual = future.set_index(["userId", "movieId"]).rating
    discounts = 1 / np.log2(np.arange(1, k + 1) + 1)
    annotated = ranked.merge(actual.rename("future_rating"), on=["userId", "movieId"], how="left", validate="many_to_one")
    annotated["future_status"] = np.select([annotated.future_rating >= like, annotated.future_rating.notna()],
                                           ["confirmed_positive", "confirmed_below4"], default="unobserved")
    rows = []
    for (model, user_id), group in annotated.groupby(["model", "userId"], sort=True):
        truth = positive.get(int(user_id), set())
        if not truth:
            continue
        ordered = group.sort_values("rank")
        if len(ordered) != k or ordered.movieId.nunique() != k:
            raise ValueError("Ranking must have exactly K distinct items.")
        hits = ordered.movieId.isin(truth).to_numpy(dtype=float)
        ideal = discounts[:min(k, len(truth))].sum()
        rows.append({"model": model, "userId": int(user_id), "positives_all": len(truth),
                     "hits": int(hits.sum()), "precision_at_10": float(hits.sum() / k),
                     "recall_at_10": float(hits.sum() / len(truth)),
                     "ndcg_at_10": float(np.dot(hits, discounts) / ideal),
                     "hit_rate_at_10": int(hits.any()), "future_rated_recommendations": int(ordered.future_rating.notna().sum()),
                     "unobserved_recommendations": int(ordered.future_rating.isna().sum()),
                     "candidate_count": int(ordered.candidate_count.iloc[0])})
    return pd.DataFrame(rows), annotated


def summarize_ranking(per_user):
    metrics = ["precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"]
    summary = per_user.groupby("model")[metrics].mean().reset_index()
    summary["users"] = summary.model.map(per_user.groupby("model").size())
    return summary


def paired_bootstrap(per_user, config):
    metrics = ["precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"]
    wide = per_user.pivot(index="userId", columns="model", values=metrics).sort_index()
    if wide.isna().any().any():
        raise ValueError("Paired inference requires the same users for every model.")
    rng = np.random.default_rng(config["seed"])
    indices = rng.integers(0, len(wide), (config["bootstrap_repeats"], len(wide)))
    rows = []
    for metric in metrics:
        for model in ["popular", "A", "B"]:
            values = wide[(metric, model)].to_numpy()
            samples = values[indices].mean(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            rows.append({"metric": metric, "comparison": model, "estimate": float(values.mean()),
                         "lower_95": float(lo), "upper_95": float(hi), "users": len(wide)})
        for model, reference in [("A", "popular"), ("B", "popular"), ("B", "A")]:
            difference = (wide[(metric, model)] - wide[(metric, reference)]).to_numpy()
            lo, hi = np.quantile(difference[indices].mean(axis=1), [.025, .975])
            rows.append({"metric": metric, "comparison": model + "-" + reference,
                         "estimate": float(difference.mean()), "lower_95": float(lo), "upper_95": float(hi),
                         "users": len(wide)})
    return pd.DataFrame(rows)
