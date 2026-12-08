"""Summarize the hidden-rating predictions and plot the two accuracies."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def summarize(output):
    cases = pd.read_csv(output / "predictions.csv")
    with_votes = cases.loc[cases.neighbor_rated.gt(0)].copy()
    with_votes["positive_share"] = with_votes.neighbor_liked / with_votes.neighbor_rated
    groups = {"below_3.5": with_votes.movie_mean.lt(3.5),
              "3.5_to_below_4": with_votes.movie_mean.between(3.5, 4, inclusive="left"),
              "4_and_above": with_votes.movie_mean.ge(4)}
    rows = []
    for label, selected in groups.items():
        rates = with_votes.loc[selected, "positive_share"]
        rows.append({"movie_mean_group": label, "test_cases": len(rates),
                     "mean_neighbor_positive_percent": 100 * rates.mean()})
    pd.DataFrame(rows).to_csv(output / "neighbor_summary.csv", index=False)

    scores = cases[["A_correct", "B_correct"]].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 2.7), layout="constrained")
    bars = ax.barh(["Model A", "Model B"], scores, color=["#92abc3", "#1966a5"])
    ax.bar_label(bars, labels=[f"{value:.2f}%" for value in scores], padding=6)
    ax.set(xlim=(0, 100), xlabel="Classification accuracy (%)")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output / "accuracy.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    summarize(parser.parse_args().output)
