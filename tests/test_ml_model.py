"""Тесты ML-модели и набора реальных данных."""

import csv
from pathlib import Path

import pytest

from ml_model import DATA_CSV, WaterQualityModel
from models import QualityClass, WaterSample, classify_score, has_critical_deviation


@pytest.fixture(scope="module")
def model():
    instance = WaterQualityModel()
    instance.train()
    return instance


def test_dataset_file_exists():
    assert DATA_CSV.exists(), "Запустите fetch_real_data.py"
    with open(DATA_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) > 1000
    assert {"timestamp", "site_id", "ph", "turbidity", "temperature"} <= set(reader.fieldnames)


def test_model_metrics(model):
    metrics = model.metrics
    assert metrics["cv_r2"] > 0.95
    assert metrics["cv_mae"] < 1.0
    assert metrics["test_r2"] > 0.95
    assert metrics["test_mae"] < 1.0
    assert metrics["agreement"] > 0.95


def test_ensemble_beats_linear(model):
    """Ансамбль деревьев должен заметно превосходить линейную регрессию."""
    metrics = model.metrics
    assert metrics["cv_r2"] > metrics["cv_linear_r2"] + 0.5
    assert metrics["cv_mae"] < metrics["cv_linear_mae"] / 5


def test_model_beats_mean_baseline(model):
    assert model.metrics["test_mae"] < model.metrics["baseline_mae"] / 10


def test_feature_importances_sum_to_one(model):
    importances = model.metrics["importances"]
    assert set(importances) == {"ph", "turbidity", "temperature"}
    assert sum(importances.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(value > 0 for value in importances.values())


@pytest.mark.parametrize(
    "values",
    [
        (7.0, 0.5, 20.0),
        (5.0, 2.0, 15.0),
        (9.0, 3.0, 1.0),
        (6.2, 0.8, 18.0),
        (8.7, 4.5, 28.0),
    ],
)
def test_prediction_in_range(model, values):
    sample = model.predict(WaterSample(*values))
    assert 0.0 <= sample.ml_index <= 100.0
    assert sample.ml_class is classify_score(
        sample.ml_index,
        has_critical_deviation(sample.ph, sample.turbidity, sample.temperature),
    )


def test_prediction_near_expert_score(model):
    """Модель обучена на оценках эксперта и должна быть близка к ним."""
    from expert_system import WaterExpertSystem

    expert = WaterExpertSystem()
    for values in [(7.0, 0.5, 20.0), (6.2, 0.8, 18.0), (7.9, 3.3, 14.8)]:
        sample = expert.analyze(WaterSample(*values))
        model.predict(sample)
        assert abs(sample.ml_index - sample.expert_score) < 5.0


def test_critical_sample_is_not_excellent(model):
    """Критическое отклонение даёт «Плохо» даже при высоком балле."""
    sample = model.predict(WaterSample(5.0, 0.5, 20.0))
    assert sample.ml_class is QualityClass.POOR
