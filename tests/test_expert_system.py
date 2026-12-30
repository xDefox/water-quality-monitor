"""Тесты экспертной системы."""

import pytest

from expert_system import WaterExpertSystem
from models import POOR_SCORE, QualityClass, WaterSample, classify_score


@pytest.fixture(scope="module")
def expert():
    return WaterExpertSystem()


def analyze(expert, ph, turbidity, temperature):
    return expert.analyze(WaterSample(ph, turbidity, temperature))


def test_ideal_sample_is_excellent(expert):
    sample = analyze(expert, 7.0, 0.5, 20.0)
    assert sample.expert_class is QualityClass.EXCELLENT
    assert sample.expert_score == 100.0
    assert sample.expert_reasons == []


def test_warning_sample_is_good(expert):
    sample = analyze(expert, 6.2, 0.8, 18.0)
    assert sample.expert_class is QualityClass.GOOD
    assert sample.expert_score == pytest.approx(72.0, abs=0.1)
    assert sample.expert_reasons


def test_critical_sample_is_poor(expert):
    sample = analyze(expert, 5.0, 2.0, 15.0)
    assert sample.expert_class is QualityClass.POOR
    assert sample.expert_score == pytest.approx(43.4, abs=0.1)


@pytest.mark.parametrize(
    "values",
    [
        (9.0, 3.0, 1.0),      # все значения допустимы, но у границ
        (8.7, 4.5, 28.0),
    ],
)
def test_low_score_is_poor(expert, values):
    sample = analyze(expert, *values)
    assert sample.expert_score < POOR_SCORE
    assert sample.expert_class is QualityClass.POOR


def test_score_boundaries():
    assert classify_score(100.0) is QualityClass.EXCELLENT
    assert classify_score(85.0) is QualityClass.EXCELLENT
    assert classify_score(84.9) is QualityClass.GOOD
    assert classify_score(50.0) is QualityClass.GOOD
    assert classify_score(49.9) is QualityClass.POOR
    assert classify_score(95.0, has_critical=True) is QualityClass.POOR


@pytest.mark.parametrize(
    "value, expected",
    [
        (6.0, "warning"),
        (6.5, "excellent"),
        (8.5, "excellent"),
        (9.0, "warning"),
        (5.99, "critical"),
        (9.01, "critical"),
    ],
)
def test_ph_boundaries(expert, value, expected):
    sample = analyze(expert, value, 0.5, 20.0)
    statuses = {d["param"]: d["status"] for d in sample.expert_details}
    assert statuses["ph"] == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "excellent"),
        (1.0, "excellent"),
        (1.01, "warning"),
        (5.0, "warning"),
        (5.01, "critical"),
    ],
)
def test_turbidity_boundaries(expert, value, expected):
    sample = analyze(expert, 7.0, value, 20.0)
    statuses = {d["param"]: d["status"] for d in sample.expert_details}
    assert statuses["turbidity"] == expected


def test_weighted_score(expert):
    """Итоговая оценка — взвешенная сумма оценок параметров."""
    sample = analyze(expert, 6.2, 0.8, 18.0)
    detail = {d["param"]: d["score"] for d in sample.expert_details}
    expected = detail["ph"] * 0.4 + detail["turbidity"] * 0.35 + detail["temperature"] * 0.25
    assert sample.expert_score == pytest.approx(round(expected, 1))


def test_reasons_explain_deviation(expert):
    sample = analyze(expert, 7.0, 5.0, 20.0)
    assert any("Мутность" in reason for reason in sample.expert_reasons)
    assert not any("pH" in reason for reason in sample.expert_reasons)
