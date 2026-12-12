"""Focused regression tests for experimental interaction-priority screening."""

import numpy as np
import pytest

from causationentropy.core import discovery
from causationentropy.core.information.joint_rescue import joint_rescue_priority


@pytest.mark.parametrize("kind", ["product", "sign", "square"])
def test_interaction_priority(kind):
    rng = np.random.default_rng(923)
    x = rng.normal(size=(1600, 12))
    h = rng.normal(size=(1600, 1))
    if kind == "product":
        y = x[:, 8] * x[:, 9]
        expected = [8, 9]
    elif kind == "sign":
        y = np.sign(x[:, 8]) * np.sign(x[:, 9])
        expected = [8, 9]
    else:
        y = x[:, 8] ** 2
        expected = [8]
    y = y + 0.3 * h[:, 0] + 0.15 * rng.normal(size=len(x))
    score, cutoff = joint_rescue_priority(x, y[:, None], h, [])
    assert set(np.flatnonzero(score >= cutoff)) == set(expected)


def test_constant_target_returns_zero_scores():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(100, 4))
    h = np.ones((100, 1))
    score, _ = joint_rescue_priority(x, np.ones((100, 1)), h, [])
    np.testing.assert_array_equal(score, np.zeros(4))


def test_joint_rescue_preserves_budget_history_and_mapping(monkeypatch):
    rng = np.random.default_rng(923)
    x = rng.normal(size=(1600, 12))
    h = rng.normal(size=(1600, 1))
    y = (x[:, 8] * x[:, 9])[:, None]
    monkeypatch.setattr(
        discovery, "information_lasso_optimal_causation_entropy", lambda *a, **k: []
    )
    monkeypatch.setattr(
        discovery, "conditional_mutual_information", lambda *a, **k: 0.0
    )

    def refine(candidate, target, history, rng, **options):
        assert candidate.shape[1] == 2
        np.testing.assert_array_equal(history, h)
        assert options["preserve_history"]
        return [0, 1]

    monkeypatch.setattr(discovery, "standard_optimal_causation_entropy", refine)
    baseline = discovery.information_screened_optimal_causation_entropy(
        x, y, h, rng, retention=0.16
    )
    experimental = discovery.information_screened_optimal_causation_entropy(
        x, y, h, rng, retention=0.16, joint_rescue=True
    )
    assert baseline == [0, 1]
    assert experimental == [8, 9]
