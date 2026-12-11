import math
import unittest

from src.clustering import (
    clusterings_at_thresholds,
    constrained_hierarchical_clustering,
)


class ConstrainedClusteringTests(unittest.TestCase):
    def test_infinity_barrier_prevents_transitive_merge(self):
        distances = (
            (0.0, 0.1, math.inf),
            (0.1, 0.0, 0.2),
            (math.inf, 0.2, 0.0),
        )

        self.assertEqual(
            constrained_hierarchical_clustering(distances, 0.5),
            [(0, 1), (2,)],
        )

    def test_single_linkage_merges_when_all_links_are_finite(self):
        distances = (
            (0.0, 0.1, 0.8),
            (0.1, 0.0, 0.3),
            (0.8, 0.3, 0.0),
        )

        self.assertEqual(
            constrained_hierarchical_clustering(distances, 0.3),
            [(0, 1, 2)],
        )

    def test_epsilon_threshold_cuts_same_hierarchy_at_multiple_levels(self):
        distances = (
            (0.0, 0.1, 0.8),
            (0.1, 0.0, 0.3),
            (0.8, 0.3, 0.0),
        )

        clusters = clusterings_at_thresholds(distances, [0.0, 0.1, 0.3])

        self.assertEqual(clusters[0.0], [(0,), (1,), (2,)])
        self.assertEqual(clusters[0.1], [(0, 1), (2,)])
        self.assertEqual(clusters[0.3], [(0, 1, 2)])

    def test_empty_and_singleton_matrices(self):
        self.assertEqual(constrained_hierarchical_clustering((), 0.5), [])
        self.assertEqual(
            constrained_hierarchical_clustering(((0.0,),), 0.5), [(0,)]
        )

    def test_rejects_asymmetric_or_negative_distances(self):
        with self.assertRaisesRegex(ValueError, "symmetric"):
            constrained_hierarchical_clustering(
                ((0.0, 0.1), (0.2, 0.0)), 0.5
            )
        with self.assertRaisesRegex(ValueError, "negative"):
            constrained_hierarchical_clustering(
                ((0.0, -0.1), (-0.1, 0.0)), 0.5
            )
        with self.assertRaisesRegex(ValueError, "square"):
            constrained_hierarchical_clustering(
                ((0.0, 0.1), (0.1,)), 0.5
            )
        with self.assertRaisesRegex(ValueError, "diagonal"):
            constrained_hierarchical_clustering(
                ((0.1, 0.1), (0.1, 0.0)), 0.5
            )

    def test_blocked_nearest_neighbor_falls_back_to_next_finite_cluster(self):
        distances = (
            (0.0, 0.1, 0.2, math.inf),
            (0.1, 0.0, math.inf, math.inf),
            (0.2, math.inf, 0.0, 0.4),
            (math.inf, math.inf, 0.4, 0.0),
        )

        self.assertEqual(
            constrained_hierarchical_clustering(distances, 0.5),
            [(0, 1), (2, 3)],
        )


if __name__ == "__main__":
    unittest.main()
