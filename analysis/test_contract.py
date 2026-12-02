"""Small independent checks of the methodological edge cases."""
import unittest

import numpy as np
import pandas as pd

from metrics import paired_bootstrap, rank_metrics
from recommender import build_context, neighbor_weights, pair_features, rank_full_catalog


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.config = {"positive_threshold": 4, "recommendation_k": 2, "neighbors": 1,
                       "minimum_observation_ratings": 1, "prediction_batch_users": 2,
                       "seed": 42, "bootstrap_repeats": 100}

    def test_future_positive_outside_catalog_stays_in_denominator(self):
        ranked = pd.DataFrame([{"model": "A", "userId": user, "rank": rank, "movieId": movie,
                                "score": 1 / rank, "candidate_count": 4}
                               for user in [1, 2, 3] for rank, movie in [(1, 10), (2, 20)]])
        future = pd.DataFrame({"userId": [1, 1, 2, 3], "movieId": [10, 99, 99, 10], "rating": [4, 5, 5, 3]})
        per_user, annotated = rank_metrics(ranked, future, self.config)
        self.assertEqual(set(per_user.userId), {1, 2})
        first = per_user.set_index("userId").loc[1]
        self.assertEqual(first.recall_at_10, .5)
        self.assertAlmostEqual(first.ndcg_at_10, 1 / (1 + 1 / np.log2(3)))
        self.assertEqual(per_user.set_index("userId").loc[2, "ndcg_at_10"], 0)
        self.assertTrue(annotated.loc[annotated.movieId.eq(20), "future_status"].eq("unobserved").all())

    def test_observation_neighbors_fallback_and_seen_ties(self):
        observed = pd.DataFrame({"userId": [1, 1, 2, 2, 3], "movieId": [10, 20, 10, 30, 40],
                                 "rating": [5., 2., 4., 3., .5]})
        movies = pd.DataFrame({"movieId": [10, 20, 30, 40], "title": ["a", "b", "c", "d"],
                              "genres": ["Drama", "Comedy", "Drama", "Comedy"]})
        context = build_context(observed, movies, self.config)
        weights = neighbor_weights(context, 1)
        self.assertEqual(weights.indices.tolist(), [1])
        self.assertEqual(weights.data.tolist(), [1.])
        features = pair_features(context, pd.DataFrame({"userId": [1, 1], "movieId": [30, 40]}))
        np.testing.assert_array_equal(features[:, -3:], [[3, 1, 0], [.5, 0, 1]])
        ranked = rank_full_catalog(context, {"popular": None}, {"users": np.array([1]), "seen": {1: {10, 40}}})
        self.assertEqual(ranked.movieId.tolist(), [20, 30])
        self.assertEqual(ranked.candidate_count.tolist(), [2, 2])

    def test_paired_bootstrap_same_users_and_determinism(self):
        rows = [{"userId": user, "model": model, "precision_at_10": value, "recall_at_10": value,
                 "ndcg_at_10": value, "hit_rate_at_10": value}
                for user in [1, 2, 3] for model, value in [("popular", .1), ("A", .2), ("B", .3)]]
        first = paired_bootstrap(pd.DataFrame(rows), self.config)
        pd.testing.assert_frame_equal(first, paired_bootstrap(pd.DataFrame(rows), self.config))
        delta = first.loc[first.comparison.eq("B-A") & first.metric.eq("ndcg_at_10")].iloc[0]
        self.assertAlmostEqual(delta.estimate, .1)
        self.assertAlmostEqual(delta.lower_95, .1)
        self.assertAlmostEqual(delta.upper_95, .1)


if __name__ == "__main__":
    unittest.main()
