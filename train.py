"""같은 사용자와 영화에 대해 A와 B를 각각 학습하고 결과를 저장한다.

재현 환경: Python 3.12, numpy==2.4.6, pandas==2.3.3, scipy==1.17.1,
scikit-learn==1.9.0
실행: python train.py --ratings ratings.csv --output run
새 출력 폴더에는 표준화와 회귀를 함께 저장한 model_a.pkl, model_b.pkl 및
metrics.csv가 생긴다. 각 행은 사용자의 영화 한 편에 대한 4점 이상 여부 예측이다.
"""
import argparse
import logging
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import model_a
import model_b
from preprocess import prepare_data

LOGISTIC_C = 1.0
SOLVER = "lbfgs"
MAX_ITERATIONS = 1000
CLASS_THRESHOLD = 0.5


def train(ratings_file, output, workers):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    features, truth, train_rows, test_rows = prepare_data(ratings_file, workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / "models"
        ready.mkdir()
        results = []
        for name, columns in [("A", model_a.FEATURES), ("B", model_b.FEATURES)]:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=LOGISTIC_C, solver=SOLVER, max_iter=MAX_ITERATIONS),
            )
            model.fit(features.iloc[train_rows][columns], truth[train_rows])
            with (ready / f"model_{name.lower()}.pkl").open("wb") as file:
                pickle.dump(model, file)

            probability = model.predict_proba(features.iloc[test_rows][columns])[:, 1]
            correct = (probability >= CLASS_THRESHOLD) == truth[test_rows]
            results.append({
                "model": name,
                "correct": int(correct.sum()),
                "total": len(test_rows),
                "accuracy_percent": 100 * correct.mean(),
            })

        metrics = pd.DataFrame(results)
        metrics.to_csv(ready / "metrics.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
        ready.rename(output)
    logging.info("Saved %s\n%s", output, metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train(args.ratings, args.output, args.workers)
