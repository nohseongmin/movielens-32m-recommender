"""Attach observation evidence to fixed examples and render saved experiment results."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recommender import pair_features, recommend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results"
    figures = results / "figures"
    figures.mkdir(exist_ok=True)
    bundle = joblib.load(root / "models/recommendation_bundle.joblib")
    examples = pd.read_csv(results / "example_recommendations.csv")
    features = pair_features(bundle["context"], examples)
    for name, column in [("movie_observation_count", 2), ("movie_observation_mean", 3),
                         ("neighbor_weighted_rating", -3), ("neighbor_count", -2), ("no_neighbor_evidence", -1)]:
        examples[name] = features[:, column]
    examples.to_csv(results / "example_recommendations.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    users = pd.read_csv(results / "example_users_frozen.csv")
    stats = pd.read_csv(results / "observation_user_stats.csv").rename(columns={"mean": "observation_mean"})
    users = users.merge(stats[["userId", "observation_mean"]], on="userId", validate="one_to_one")
    users.to_csv(results / "example_user_summary.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    # Publish only aggregate coverage and pseudonymous examples, never source user IDs.
    coverage = pd.read_csv(results / "candidate_neighbor_coverage.csv")
    coverage.groupby("split").agg(
        users=("userId", "size"),
        mean_candidate_count=("candidate_count", "mean"),
        min_candidate_count=("candidate_count", "min"),
        max_candidate_count=("candidate_count", "max"),
        mean_neighbor_coverage=("candidate_neighbor_coverage", "mean"),
        min_neighbor_coverage=("candidate_neighbor_coverage", "min"),
        max_neighbor_coverage=("candidate_neighbor_coverage", "max"),
    ).to_csv(results / "candidate_neighbor_summary.csv", encoding="utf-8", float_format="%.12g")
    example_order = users.sort_values("history_quantile").userId.tolist()
    labels = {user_id: f"Case {index + 1}" for index, user_id in enumerate(example_order)}
    public_examples = examples.assign(case=examples.userId.map(labels))
    public_examples = public_examples[["case", "model", "rank", "title", "genres", "score", "future_status"]]
    public_examples.to_csv(results / "recommendation_examples.csv", index=False, encoding="utf-8", float_format="%.12g")
    verified = []
    for user_id in users.userId:
        actual = recommend(bundle, int(user_id)).sort_values(["model", "rank"])
        expected = examples.loc[examples.userId.eq(user_id)].sort_values(["model", "rank"])
        if actual.movieId.tolist() != expected.movieId.tolist():
            raise AssertionError("Reproduced recommendation order differs from saved output.")
        np.testing.assert_allclose(actual.score, expected.score, rtol=1e-10, atol=1e-12)
        verified.append({"userId": int(user_id), "top10_each_model_exact_order": True,
                         "maximum_score_difference": float(np.abs(actual.score.to_numpy() - expected.score.to_numpy()).max())})
    (results / "recommendation_reproduction.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
    colors = {"popular": "#8795a4", "A": "#244661", "B": "#007d79"}
    ranking = pd.read_csv(results / "test_ranking_metrics.csv").set_index("model").loc[["popular", "A", "B"]]
    uncertainty = pd.read_csv(results / "ranking_uncertainty.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, metric, label in zip(axes, ["ndcg_at_10", "recall_at_10"], ["NDCG@10", "Recall@10"]):
        ci = uncertainty.loc[uncertainty.metric.eq(metric)].set_index("comparison").loc[ranking.index]
        y = ranking[metric].to_numpy()
        axis.bar(ranking.index, y, color=[colors[name] for name in ranking.index])
        axis.errorbar(np.arange(3), y, yerr=np.vstack((y - ci.lower_95, ci.upper_95 - y)), fmt="none", color="#203040", capsize=5)
        axis.set(ylabel=label, title="전체 후보 추천 · 사용자 평균")
        axis.set_ylim(0, max(ci.upper_95) * 1.25)
        for index, value in enumerate(y):
            axis.text(index, ci.upper_95.iloc[index] + max(ci.upper_95) * .035, f"{value:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(figures / "ranking_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    importance = pd.read_csv(results / "importance.csv")
    top = importance.loc[importance.metric.eq("f1")].nlargest(6, "mean_decrease").sort_values("mean_decrease")
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(top.feature, top.mean_decrease, xerr=top["std"], capsize=4, color=colors["B"])
    axis.set(xlabel="특징을 섞었을 때 검증 분류 F1 감소", title="모델 B의 순열 중요도 · 3회 반복")
    fig.tight_layout()
    fig.savefig(figures / "permutation_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    ratings = pd.read_csv(results / "rating_distribution.csv")
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar(ratings.rating.astype(str), ratings["count"], color=[colors["B"] if r >= 4 else colors["popular"] for r in ratings.rating])
    axis.set(xlabel="별점", ylabel="관측 평가 수", title="2020~2021년 관측 별점의 분포")
    fig.tight_layout()
    fig.savefig(figures / "rating_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    classification = pd.read_csv(results / "test_classification_metrics.csv")
    fig, axis = plt.subplots(figsize=(8, 4))
    x = np.arange(len(classification))
    axis.bar(x - .18, classification.f1, .36, label="F1", color=colors["A"])
    axis.bar(x + .18, classification.auc, .36, label="ROC-AUC", color=colors["B"])
    axis.set(xticks=x, xticklabels=classification.model, ylim=(0, 1), title="실제 미래 평가에 대한 보조 분류 성능")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "classification_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
