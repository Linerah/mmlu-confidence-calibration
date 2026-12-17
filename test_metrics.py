import numpy as np
import pytest

import metrics
import mmlu


def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.array([0.75] * 4 + [0.25] * 4)
    correct = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    assert metrics.ece(conf, correct) == pytest.approx(0.0)


def test_ece_measures_overconfidence_gap():
    conf = np.ones(10)
    correct = np.array([1] * 6 + [0] * 4)
    assert metrics.ece(conf, correct) == pytest.approx(0.4)


def test_ece_weights_bins_by_size():
    conf = np.array([0.95, 0.95, 0.95, 0.15])
    correct = np.array([1, 1, 0, 1])
    expected = (3 * abs(2 / 3 - 0.95) + 1 * abs(1.0 - 0.15)) / 4
    assert metrics.ece(conf, correct) == pytest.approx(expected)


def test_temperature_recovers_known_miscalibration():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(20000, 4)) * 2.0
    probs = np.exp(true_logits) / np.exp(true_logits).sum(axis=1, keepdims=True)
    gold = np.array([rng.choice(4, p=p) for p in probs])
    overconfident = true_logits * 3.0
    temperature = metrics.fit_temperature(overconfident, gold)
    assert temperature == pytest.approx(3.0, rel=0.05)
    correct = overconfident.argmax(axis=1) == gold
    before = metrics.ece(metrics.max_prob(overconfident), correct)
    after = metrics.ece(metrics.max_prob(overconfident, temperature), correct)
    assert before > 0.1 and after < 0.02


def test_selective_curve_ranks_by_confidence_and_ends_at_overall_accuracy():
    conf = np.array([0.2, 0.9, 0.6, 0.4])
    correct = np.array([0, 1, 1, 0])
    coverage, accuracy = metrics.selective_curve(conf, correct)
    assert coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert accuracy.tolist() == pytest.approx([1.0, 1.0, 2 / 3, 0.5])
    assert metrics.accuracy_at_coverage(conf, correct, 0.5) == pytest.approx(1.0)


def test_selective_curve_does_not_depend_on_order_within_ties():
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.5])
    one_order = metrics.selective_curve(conf, np.array([1, 1, 0, 0, 0]))[1]
    other_order = metrics.selective_curve(conf, np.array([0, 0, 1, 1, 0]))[1]
    assert one_order.tolist() == pytest.approx(other_order.tolist())
    assert one_order.tolist() == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.4])


def test_threshold_stats_reports_coverage_and_accuracy():
    conf = np.array([0.95, 0.9, 0.6, 0.3])
    correct = np.array([1, 0, 1, 0])
    assert metrics.threshold_stats(conf, correct, 0.9) == pytest.approx((0.5, 0.5))
    coverage, accuracy = metrics.threshold_stats(conf, correct, 0.99)
    assert coverage == 0.0 and np.isnan(accuracy)


def test_isotonic_maps_stated_confidence_to_observed_accuracy():
    conf = np.array([0.9] * 10 + [0.5] * 10)
    correct = np.array([1] * 6 + [0] * 4 + [1] * 2 + [0] * 8)
    calibrated = metrics.fit_isotonic(conf, correct).predict(np.array([0.9, 0.5]))
    assert calibrated.tolist() == pytest.approx([0.6, 0.2])


@pytest.mark.parametrize(
    "reply, expected",
    [("85", 0.85), ("85%", 0.85), ("100\n", 1.0), ("0", 0.0), ("0.85", 0.85), ("I am 70 percent sure", 0.7), ("95.5", 0.955)],
)
def test_parse_confidence_reads_percentages_and_probabilities(reply, expected):
    assert mmlu.parse_confidence(reply) == pytest.approx(expected)


@pytest.mark.parametrize("reply", ["", "very confident", "1000"])
def test_parse_confidence_rejects_unusable_replies(reply):
    assert mmlu.parse_confidence(reply) is None
