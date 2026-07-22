import numpy as np

from lib.hardness import assign_tertiles, hardness_from_probs


def test_assign_tertiles_orders_high_scores_as_hard():
    buckets, cutoffs = assign_tertiles(np.arange(9, dtype=float), hard_is_high=True)

    assert buckets[:3] == ["Easy"] * 3
    assert buckets[3:6] == ["Medium"] * 3
    assert buckets[6:] == ["Hard"] * 3
    assert cutoffs[0] < cutoffs[1]


def test_margin_hardness_peaks_at_decision_boundary():
    assignment = hardness_from_probs(np.array([0.0, 0.5, 1.0]))

    assert assignment.scores.tolist() == [0.0, 1.0, 0.0]
    assert assignment.buckets[1] == "Hard"
