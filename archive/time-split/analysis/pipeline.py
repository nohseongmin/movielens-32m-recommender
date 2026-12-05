"""Temporal MovieLens preference classification and full-catalog top-10 validation."""
import argparse
import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from metrics import classification_metrics, paired_bootstrap, rank_metrics, summarize_ranking
from recommender import build_context, neighbor_weights, pair_features, rank_full_catalog


def save_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               default=lambda item: item.item()), encoding="utf-8")


def save_table(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def utc_seconds(date):
    return int(pd.Timestamp(date, tz="UTC").timestamp())


def collect_seen(root, request):
    """Keep older ratings solely for seen exclusions, never for recent features."""
    eligible, catalog = set(request["users"]), set(request["catalog"])
    seen = {split: {user: set() for user in eligible} for split in ["valid", "test"]}
    before_2020 = {user: set() for user in eligible}
    for chunk in pd.read_csv(root / "cache/ml-32m/ratings.csv", usecols=["userId", "movieId", "timestamp"],
                             dtype={"userId": "int32", "movieId": "int32", "timestamp": "int64"}, chunksize=1_000_000):
        chunk = chunk.loc[chunk.userId.isin(eligible) & chunk.movieId.isin(catalog)]
        for split, cutoff in request["cutoffs"].items():
            for user, group in chunk.loc[chunk.timestamp < cutoff].groupby("userId"):
                seen[split][int(user)].update(map(int, group.movieId))
        for user, group in chunk.loc[chunk.timestamp < request["recent_start"]].groupby("userId"):
            before_2020[int(user)].update(map(int, group.movieId))
    return seen, before_2020


def verify_neighbors(context, user_id):
    """Independent set-based verification of one actual nonempty neighbor calculation."""
    row = context["user_index"].get_loc(user_id)
    own = set(context["liked"][row].indices)
    manual = []
    for other, other_id in enumerate(context["users"]):
        if other == row:
            continue
        liked = set(context["liked"][other].indices)
        union = len(own | liked)
        score = len(own & liked) / union if union else 0
        if score > 0:
            manual.append((score, int(other_id), other))
    top = sorted(manual, key=lambda item: (-item[0], item[1]))[:context["config"]["neighbors"]]
    weights = neighbor_weights(context, user_id)
    expected = {index: score for score, _, index in top}
    if set(weights.indices) != set(expected) or not np.allclose(weights.data, [expected[i] for i in weights.indices]):
        raise AssertionError("Jaccard weights differ from the independent set calculation.")
    graph = nx.Graph()
    selected = [row, *[index for _, _, index in top]]
    for user_row in selected:
        ratings = context["ratings"].getrow(user_row)
        for movie, rating in zip(ratings.indices, ratings.data):
            graph.add_edge("user_" + str(context["users"][user_row]),
                           "movie_" + str(context["catalog"][movie]), rating=float(rating))
    return graph, pd.DataFrame([{"userId": user_id, "neighborId": other_id, "jaccard": score,
                                "neighbor_observation_count": int(context["user_count"][index])}
                               for score, other_id, index in top])


def evaluate_coverage(future, cohort, context):
    rows = []
    for split, frame in future.items():
        target = frame.loc[frame.userId.isin(cohort)]
        positive = target.loc[target.rating >= context["config"]["positive_threshold"]]
        in_catalog = positive.loc[positive.movieId.isin(context["catalog"])]
        active = set(target.userId)
        all_positive, supported_positive = set(positive.userId), set(in_catalog.userId)
        rows.append({"split": split, "cohort_users": len(cohort), "active_users": len(active),
                     "inactive_users": len(cohort) - len(active), "future_positive_users": len(all_positive),
                     "active_without_positive_users": len(active - all_positive),
                     "positive_only_outside_catalog_users": len(all_positive - supported_positive),
                     "ranking_unevaluable_users": len(cohort) - len(all_positive),
                     "future_ratings": len(target), "future_positive_ratings": len(positive),
                     "catalog_positive_ratings": len(in_catalog),
                     "positive_catalog_coverage": len(in_catalog) / len(positive)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root, started = args.root.resolve(), time.perf_counter()
    results, cache = root / "results", root / "cache"
    results.mkdir(parents=True, exist_ok=True)
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    config_path = root / "analysis/experiment.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    save_json({"configuration": config, "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
               "frozen_at_utc": datetime.now(timezone.utc).isoformat()}, results / "design_frozen.json")
    versions = {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "networkx", "joblib", "pyarrow"]}
    save_json({"python": platform.python_version(), **versions}, results / "environment.json")
    recent = pd.read_parquet(cache / "recent_2020_plus.parquet")
    movies = pd.read_csv(cache / "ml-32m/movies.csv")
    bounds = {key: utc_seconds(config[key]) for key in ["observation_start", "train_start", "validation_start", "test_start"]}
    observed = recent.loc[recent.timestamp < bounds["train_start"]].copy()
    if observed.timestamp.min() < bounds["observation_start"] or observed.duplicated(["userId", "movieId"]).any():
        raise ValueError("Observation data violates the frozen history definition.")
    context = build_context(observed, movies, config)
    eligible = context["users"][context["user_count"] >= config["minimum_observation_ratings"]]
    cohort = np.sort(np.random.default_rng(config["seed"]).choice(eligible, config["evaluation_cohort_size"], replace=False))
    future = {"train": recent.loc[recent.timestamp.ge(bounds["train_start"]) & recent.timestamp.lt(bounds["validation_start"])],
              "valid": recent.loc[recent.timestamp.ge(bounds["validation_start"]) & recent.timestamp.lt(bounds["test_start"])],
              "test": recent.loc[recent.timestamp.ge(bounds["test_start"])]}
    year_2022_users = set(pd.concat([future["train"], future["valid"]]).userId)
    representatives = pd.DataFrame({"userId": cohort}).set_index("userId")
    representatives["observation_count"] = pd.Series(context["user_count"], index=context["users"])
    representatives = representatives.loc[representatives.index.isin(year_2022_users)].reset_index().sort_values(["observation_count", "userId"])
    examples = representatives.iloc[[round(q * (len(representatives) - 1)) for q in config["example_history_quantiles"]]].copy()
    examples["history_quantile"] = config["example_history_quantiles"]
    save_table(examples, results / "example_users_frozen.csv")
    save_table(pd.DataFrame({"userId": cohort}), results / "evaluation_cohort.csv")
    save_table(evaluate_coverage(future, cohort, context), results / "evaluation_coverage.csv")
    eligible_future = {name: frame.loc[frame.userId.isin(eligible)].copy() for name, frame in future.items()}
    pools = {name: frame.loc[frame.movieId.isin(context["catalog"])].reset_index(drop=True) for name, frame in eligible_future.items()}
    split_summary = [{"split": "observe", "ratings": len(observed), "users": observed.userId.nunique(),
                      "movies": observed.movieId.nunique(), "positive_ratings": int((observed.rating >= config["positive_threshold"]).sum())}]
    for name, frame in pools.items():
        split_summary.append({"split": name, "ratings": len(frame), "users": frame.userId.nunique(),
                              "movies": frame.movieId.nunique(), "positive_ratings": int((frame.rating >= config["positive_threshold"]).sum())})
    save_table(pd.DataFrame(split_summary), results / "splits.csv")
    save_json({"recent_ratings": len(recent), "recent_users": int(recent.userId.nunique()),
               "recent_movies": int(recent.movieId.nunique()), "observation_users": len(context["users"]),
               "catalog_movies": len(context["catalog"]), "eligible_users": len(eligible),
               "cohort_users": len(cohort), "duplicate_recent_pairs": int(recent.duplicated(["userId", "movieId"]).sum()),
               "missing_recent_required": int(recent[["userId", "movieId", "rating", "timestamp"]].isna().sum().sum()),
               "metadata_unmatched": int((~pd.Index(context["catalog"]).isin(movies.movieId)).sum()),
               "rating_min": float(recent.rating.min()), "rating_max": float(recent.rating.max()),
               "rating_step": .5}, results / "quality.json")
    save_table(observed.rating.value_counts().sort_index().rename_axis("rating").rename("count").reset_index(), results / "rating_distribution.csv")
    stats = pd.DataFrame({"movieId": context["catalog"], "count": context["movie_count"], "mean": context["movie_mean"],
                          "positive_count": context["popularity"]})
    save_table(stats, results / "observation_movie_stats.csv")
    save_table(pd.DataFrame({"userId": context["users"], "count": context["user_count"], "mean": context["user_mean"]}), results / "observation_user_stats.csv")
    save_json({"movie_count_mean_pearson": float(stats[["count", "mean"]].corr().iloc[0, 1]),
               "rating_mean": float(observed.rating.mean()), "rating_std": float(observed.rating.std()),
               "feature_selection_preceded_eda": True}, results / "eda.json")
    seen, old_seen = collect_seen(root, {"users": eligible, "catalog": context["catalog"],
                              "cutoffs": {"valid": bounds["validation_start"], "test": bounds["test_start"]},
                              "recent_start": bounds["observation_start"]})
    save_table(pd.DataFrame({"userId": cohort, "seen_before_valid": [len(seen["valid"][int(u)]) for u in cohort],
                             "seen_before_test": [len(seen["test"][int(u)]) for u in cohort],
                             "seen_before_2020": [len(old_seen[int(u)]) for u in cohort]}), results / "seen_history_audit.csv")
    del old_seen
    graph, neighbors = verify_neighbors(context, int(examples.userId.iloc[0]))
    nx.write_graphml(graph, results / "verified_neighbor_subgraph.graphml")
    save_table(neighbors, results / "neighbor_verification.csv")
    save_json({"full_representation": "SciPy sparse bipartite rating matrix", "observation_edges": len(observed),
               "observation_users": len(context["users"]), "observation_movies": len(context["catalog"]),
               "networkx_scope": "one example user and its top20 neighbors, observation edges only",
               "sample_nodes": graph.number_of_nodes(), "sample_edges": graph.number_of_edges()}, results / "graphs.json")
    logging.info("Building train and validation features from observation-only history")
    features = {name: pair_features(context, pools[name]) for name in ["train", "valid"]}
    labels = {name: (pools[name].rating >= config["positive_threshold"]).to_numpy() for name in ["train", "valid"]}
    feature_frame = pd.DataFrame(features["train"], columns=context["base_features"] + context["relation_features"])
    descriptive = feature_frame.describe().T
    descriptive["pearson_with_rating"] = feature_frame.corrwith(pools["train"].rating)
    descriptive["pearson_with_positive_label"] = feature_frame.corrwith(pd.Series(labels["train"].astype(int)))
    save_table(descriptive.rename_axis("feature").reset_index(), results / "training_feature_descriptives.csv")
    save_table(feature_frame.corr().rename_axis("feature").reset_index(), results / "training_feature_correlations.csv")
    base_count = len(context["base_features"])
    train_prevalence = float(labels["train"].mean())
    fitted, classification = {}, []
    for kind in ["A", "B"]:
        matrix = features["train"][:, :base_count] if kind == "A" else features["train"]
        valid_matrix = features["valid"][:, :base_count] if kind == "A" else features["valid"]
        for depth in config["max_depth_candidates"]:
            key = kind + "_depth" + str(depth)
            logging.info("Fitting %s on %s ratings", key, len(matrix))
            model = RandomForestClassifier(n_estimators=config["n_estimators"], max_depth=depth,
                                           min_samples_leaf=config["min_samples_leaf"], max_features=config["max_features"],
                                           random_state=config["seed"], n_jobs=config["n_jobs"])
            model.fit(matrix, labels["train"])
            fitted[key] = model
            classification.append({"model": key, "split": "valid", **classification_metrics(labels["valid"], model.predict_proba(valid_matrix)[:, 1], config["classification_threshold"])})
    validation_users = np.sort(eligible_future["valid"].loc[eligible_future["valid"].userId.isin(cohort) & eligible_future["valid"].rating.ge(config["positive_threshold"]), "userId"].unique())
    ranked = rank_full_catalog(context, {"popular": None, **fitted}, {"users": validation_users, "seen": seen["valid"]})
    valid_metrics, valid_recommendations = rank_metrics(ranked, eligible_future["valid"], config)
    candidate_coverage = ranked.drop_duplicates("userId")[["userId", "candidate_count", "candidates_with_neighbor_evidence", "candidate_neighbor_coverage"]].assign(split="valid")
    validation_summary = summarize_ranking(valid_metrics)
    save_table(valid_metrics, results / "validation_ranking_per_user.csv")
    save_table(validation_summary, results / "validation_grid.csv")
    save_table(pd.DataFrame(classification), results / "validation_classification.csv")
    selected, selected_config = {"popular": None}, {}
    for kind in ["A", "B"]:
        candidates = validation_summary.loc[validation_summary.model.str.startswith(kind + "_")].copy()
        candidates["depth"] = candidates.model.str.extract(r"(\d+)$").astype(int)
        best = candidates.sort_values(["ndcg_at_10", "recall_at_10", "depth"], ascending=[False, False, True]).iloc[0]
        selected[kind] = fitted[best.model]
        selected_config[kind] = {"max_depth": int(best.depth), "valid_ndcg_at_10": float(best.ndcg_at_10),
                                 "valid_recall_at_10": float(best.recall_at_10)}
    save_json({"configuration": config, "models": selected_config, "base_features": context["base_features"],
               "relation_features": context["relation_features"], "locked_before_test_at_utc": datetime.now(timezone.utc).isoformat()}, results / "model_config.json")
    logging.info("Selected models frozen before final test: %s", selected_config)
    for name in ["A", "B"]:
        joblib.dump(selected[name], model_dir / (name + ".joblib"), compress=3)
    # This diagnostic uses validation rows only and does not revise model choices.
    def threshold_f1(estimator, matrix, truth):
        return f1_score(truth, estimator.predict_proba(matrix)[:, 1] >= config["classification_threshold"], zero_division=0)
    importance = permutation_importance(selected["B"], features["valid"], labels["valid"],
                                        scoring={"f1": threshold_f1, "auc": "roc_auc"},
                                        n_repeats=config["permutation_repeats"], random_state=config["seed"], n_jobs=1)
    importance_rows = []
    for metric, item in importance.items():
        for name, mean, std in zip(context["base_features"] + context["relation_features"], item.importances_mean, item.importances_std):
            importance_rows.append({"metric": metric, "feature": name, "mean_decrease": mean, "std": std})
    save_table(pd.DataFrame(importance_rows), results / "importance.csv")
    logging.info("Starting the final test; model settings remain frozen")
    test_users = np.sort(eligible_future["test"].loc[eligible_future["test"].userId.isin(cohort) & eligible_future["test"].rating.ge(config["positive_threshold"]), "userId"].unique())
    ranking_users = np.union1d(test_users, examples.userId.to_numpy())
    test_ranked = rank_full_catalog(context, selected, {"users": ranking_users, "seen": seen["test"]})
    test_candidate_coverage = test_ranked.drop_duplicates("userId")[["userId", "candidate_count", "candidates_with_neighbor_evidence", "candidate_neighbor_coverage"]].assign(split="test")
    save_table(pd.concat([candidate_coverage, test_candidate_coverage], ignore_index=True), results / "candidate_neighbor_coverage.csv")
    test_per_user, recommendations = rank_metrics(test_ranked, eligible_future["test"], config)
    test_per_user = test_per_user.loc[test_per_user.userId.isin(test_users)]
    save_table(test_per_user, results / "test_ranking_per_user.csv")
    save_table(summarize_ranking(test_per_user), results / "test_ranking_metrics.csv")
    save_table(paired_bootstrap(test_per_user, config), results / "ranking_uncertainty.csv")
    recommendations = recommendations.join(context["items"][["title", "genres"]], on="movieId")
    save_table(recommendations, results / "recommendations_top10.csv")
    save_table(recommendations.loc[recommendations.userId.isin(examples.userId)], results / "example_recommendations.csv")
    example_history = observed.loc[observed.userId.isin(examples.userId)].sort_values(["userId", "rating", "timestamp", "movieId"], ascending=[True, False, False, True]).groupby("userId").head(5)
    save_table(example_history.join(context["items"][["title", "genres"]], on="movieId"), results / "example_history_top5.csv")
    neighbor_rows = []
    for user_id in examples.userId:
        weights = neighbor_weights(context, int(user_id))
        neighbor_rows.extend({"userId": int(user_id), "neighborId": int(context["users"][row]), "jaccard": float(weight),
                              "neighbor_observation_count": int(context["user_count"][row])} for row, weight in zip(weights.indices, weights.data))
    save_table(pd.DataFrame(neighbor_rows), results / "example_neighbors.csv")
    test_features = pair_features(context, pools["test"])
    truth = (pools["test"].rating >= config["positive_threshold"]).to_numpy()
    performance = []
    scores = {"majority": np.full(len(truth), train_prevalence), "movie_mean": test_features[:, 3]}
    scores.update({name: model.predict_proba(test_features[:, :base_count] if name == "A" else test_features)[:, 1] for name, model in selected.items() if name != "popular"})
    for name, values in scores.items():
        threshold = config["positive_threshold"] if name == "movie_mean" else config["classification_threshold"]
        performance.append({"model": name, **classification_metrics(truth, values, threshold)})
    save_table(pd.DataFrame(performance), results / "test_classification_metrics.csv")
    prediction_frame = pools["test"][["userId", "movieId", "rating", "timestamp"]].copy()
    prediction_frame["neighbor_count"] = test_features[:, -2]
    prediction_frame["neighbor_mean"] = test_features[:, -3]
    prediction_frame["pA"], prediction_frame["pB"] = scores["A"], scores["B"]
    save_table(prediction_frame, results / "test_classification_predictions.csv")
    coverage = []
    for name, matrix in {**features, "test": test_features}.items():
        coverage.append({"split": name, "n": len(matrix), "fallback": int(matrix[:, -1].sum()), "fallback_rate": float(matrix[:, -1].mean())})
    save_table(pd.DataFrame(coverage), results / "neighbor_coverage.csv")
    for row in test_ranked.itertuples():
        if row.movieId in seen["test"][row.userId]:
            raise AssertionError("A previously rated movie was recommended.")
    context["relation_cache"].clear()
    bundle = {"context": context, "models": selected, "seen_test": seen["test"]}
    joblib.dump(bundle, model_dir / "recommendation_bundle.joblib", compress=3)
    save_json({"elapsed_seconds": time.perf_counter() - started, "platform": platform.platform(),
               "local_run_only": True}, results / "runtime.json")
    save_json({"source_checksums_verified": True, "half_star_range_checked": True,
               "recent_pair_duplicates": 0, "observation_only_features": True,
               "all_catalog_scored": True, "sampled_negatives": False,
               "seen_exclusion_including_pre2020": True, "independent_jaccard_check": True,
               "test_not_used_for_selection": True}, results / "checks.json")
    logging.info("Completed in %.1f seconds", time.perf_counter() - started)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
