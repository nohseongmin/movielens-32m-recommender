"""Summarize recent ratings without fitting or selecting a prediction model."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


def distribution(values):
    return {"min": int(values.min()), "p25": float(values.quantile(.25)),
            "median": float(values.median()), "p75": float(values.quantile(.75)),
            "p90": float(values.quantile(.9)), "p95": float(values.quantile(.95)),
            "max": int(values.max()), "mean": float(values.mean()),
            "users_ge20": int((values >= 20).sum()), "users_ge50": int((values >= 50).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    start = int(pd.Timestamp(config["recent_start"], tz="UTC").timestamp())
    recent_parts = []
    total = 0
    first, last = np.iinfo(np.int64).max, 0
    for chunk in pd.read_csv(args.cache / "ml-32m" / "ratings.csv",
                             dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
                             chunksize=config["csv_chunk_rows"]):
        if chunk.isna().any().any() or not chunk.rating.between(.5, 5).all():
            raise ValueError("Invalid required rating fields or rating range.")
        if not np.equal(chunk.rating * 2, np.floor(chunk.rating * 2)).all():
            raise ValueError("Ratings must be in half-star increments.")
        total += len(chunk)
        first, last = min(first, int(chunk.timestamp.min())), max(last, int(chunk.timestamp.max()))
        recent_parts.append(chunk.loc[chunk.timestamp >= start])
    if total != config["expected_rows"]:
        raise ValueError("Rating count differs from the official README.")
    recent = pd.concat(recent_parts, ignore_index=True)
    recent["year"] = pd.to_datetime(recent.timestamp, unit="s", utc=True).dt.year.astype("int16")
    recent.to_parquet(args.cache / "recent_2020_plus.parquet", index=False)
    years = []
    for year, frame in recent.groupby("year", sort=True):
        years.append({"year": int(year), "ratings": len(frame), "users": frame.userId.nunique(),
                      "movies": frame.movieId.nunique(), "positive_rate_ge4": float((frame.rating >= 4).mean()),
                      **distribution(frame.groupby("userId").size())})
    yearly = pd.DataFrame(years)
    yearly.to_csv(args.results / "profile_yearly.csv", index=False, encoding="utf-8-sig")
    user_history = recent.groupby(["userId", "year"]).size().unstack(fill_value=0)
    user_history["total_recent"] = user_history.sum(axis=1)
    user_history.reset_index().to_csv(args.results / "profile_user_history.csv", index=False)
    summary = {"all_rows": total, "all_start_utc": pd.Timestamp(first, unit="s", tz="UTC").isoformat(),
               "all_end_utc": pd.Timestamp(last, unit="s", tz="UTC").isoformat(),
               "recent_ratings": len(recent), "recent_users": int(recent.userId.nunique()),
               "recent_movies": int(recent.movieId.nunique()),
               "recent_pair_duplicates": int(recent.duplicated(["userId", "movieId"]).sum()),
               "recent_user_history": distribution(recent.groupby("userId").size())}
    scenarios = []
    for observed_end in ["2021-01-01", "2022-01-01"]:
        cutoff = int(pd.Timestamp(observed_end, tz="UTC").timestamp())
        observed = recent.loc[recent.timestamp < cutoff]
        counts = observed.groupby("userId").size()
        eligible = counts.index[counts >= 20]
        catalog = pd.Index(observed.movieId.unique())
        for year in sorted(recent.year.unique()):
            if year < int(observed_end[:4]):
                continue
            target = recent.loc[recent.year.eq(year) & recent.userId.isin(eligible)]
            positive = target.loc[target.rating >= 4]
            supported = positive.loc[positive.movieId.isin(catalog)]
            scenarios.append({"observed_end_exclusive": observed_end, "target_year": int(year),
                              "observation_ratings": len(observed), "observation_users": observed.userId.nunique(),
                              "catalog_movies": len(catalog), "eligible_users_past_ge20": len(eligible),
                              "target_ratings": len(target), "target_users": target.userId.nunique(),
                              "target_positive_ratings": len(positive), "target_positive_users": positive.userId.nunique(),
                              "catalog_positive_ratings": len(supported), "catalog_positive_users": supported.userId.nunique(),
                              "catalog_positive_coverage": len(supported) / len(positive) if len(positive) else None})
    pd.DataFrame(scenarios).to_csv(args.results / "profile_temporal_scenarios.csv", index=False, encoding="utf-8-sig")
    (args.results / "profile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Summary: %s", summary)
    logging.info("Yearly profile:\n%s", yearly.to_string(index=False))
    logging.info("Temporal profile:\n%s", pd.DataFrame(scenarios).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
