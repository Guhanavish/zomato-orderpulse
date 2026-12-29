"""Unit tests for hand-coded NumPy Haversine, L2 normalisation, and cosine similarity."""

from __future__ import annotations

import unittest

import numpy as np

from orderpulse.features.geo import cosine_similarity, haversine_km, l2_normalize


class TestGeoAndVectorMaths(unittest.TestCase):
    """Verify Haversine and cosine maths against known reference values (Week 1 deliverable)."""

    def test_haversine_known_indian_city_pair_and_zero(self) -> None:
        # Bengaluru (12.9716, 77.5946) -> Mumbai (19.0760, 72.8777) ~ 845.3 km
        dist = haversine_km(
            np.array([12.9716, 12.9716]),
            np.array([77.5946, 77.5946]),
            np.array([19.0760, 12.9716]),
            np.array([72.8777, 77.5946]),
        )
        self.assertAlmostEqual(float(dist[0]), 845.3, delta=2.0)
        self.assertAlmostEqual(float(dist[1]), 0.0, places=6)

    def test_l2_normalize_turns_cosine_into_exact_dot_product(self) -> None:
        rng = np.random.default_rng(42)
        query = rng.normal(size=(16,)).astype(np.float32)
        corpus = rng.normal(size=(10, 16)).astype(np.float32)

        q_norm = l2_normalize(query)
        c_norm = l2_normalize(corpus)

        # Unit norms
        self.assertAlmostEqual(float(np.linalg.norm(q_norm)), 1.0, places=5)
        self.assertTrue(np.allclose(np.linalg.norm(c_norm, axis=1), 1.0, atol=1e-5))

        # Dot product on L2-normalised vectors equals cosine similarity
        dot_scores = c_norm @ q_norm
        cos_scores = cosine_similarity(query, corpus)
        self.assertTrue(np.allclose(dot_scores, cos_scores, atol=1e-5))

    def test_cosine_similarity_orthogonal_identical_and_zero(self) -> None:
        a = np.array([3.0, 4.0])
        b = np.array([-4.0, 3.0])
        z = np.array([0.0, 0.0])
        self.assertAlmostEqual(float(cosine_similarity(a, a)), 1.0, places=6)
        self.assertAlmostEqual(float(cosine_similarity(a, b)), 0.0, places=6)
        self.assertAlmostEqual(float(cosine_similarity(a, z)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
