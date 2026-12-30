"""ML-модель: ансамбль деревьев решений, обученный на реальных данных мониторинга.

Данные загружаются из ``data/water_quality_samples.csv`` — это результаты
полевых измерений Water Quality Portal (USGS / EPA). Целевая переменная —
интегральная оценка экспертной системы (0–100), поэтому модель выступает
быстрым приближением правил (surrogate model) и позволяет оценить вклад
каждого показателя. Класс качества переводится по той же шкале, что и в
экспертной системе (``models.classify_score``).
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

from expert_system import WaterExpertSystem
from models import WaterSample, QualityClass, classify_score, has_critical_deviation

DATA_CSV = Path(__file__).parent / "data" / "water_quality_samples.csv"
META_JSON = Path(__file__).parent / "data" / "dataset_meta.json"

FEATURE_NAMES = ("ph", "turbidity", "temperature")
FEATURE_TITLES = {
    "ph": "pH",
    "turbidity": "Мутность",
    "temperature": "Температура",
}


@dataclass
class TrainingConfig:
    """Конфигурация обучения модели."""
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 200
    cv_folds: int = 5


class WaterQualityModel:
    """Регрессионная модель, предсказывающая интегральную оценку качества."""

    def __init__(self, config: Optional[TrainingConfig] = None,
                 dataset_path: Optional[Path] = None) -> None:
        self.config = config or TrainingConfig()
        self.dataset_path = Path(dataset_path) if dataset_path else DATA_CSV
        self.model: Optional[RandomForestRegressor] = None
        self._linear: Optional[LinearRegression] = None
        self._is_trained = False
        self._metrics: dict = {}
        self._dataset_info: dict = {}

    # ------------------------------------------------------------------
    # Данные
    # ------------------------------------------------------------------
    def load_dataset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Прочитать реальные пробы и рассчитать для каждой оценку эксперта.

        Возвращает признаки, целевую оценку и идентификаторы точек наблюдения:
        они нужны, чтобы тестовая выборка не содержала точки из обучающей.
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Нет файла данных {self.dataset_path}. "
                "Запустите: ./venv/bin/python fetch_real_data.py"
            )

        expert = WaterExpertSystem()
        features: list[list[float]] = []
        targets: list[float] = []
        groups: list[str] = []
        class_counts = {cls.value: 0 for cls in QualityClass}
        with open(self.dataset_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sample = WaterSample(
                    ph=float(row["ph"]),
                    turbidity=float(row["turbidity"]),
                    temperature=float(row["temperature"]),
                    timestamp=row.get("timestamp", ""),
                )
                expert.analyze(sample)
                features.append([sample.ph, sample.turbidity, sample.temperature])
                targets.append(sample.expert_score or 0.0)
                groups.append(str(row.get("site_id") or f"row-{len(groups)}"))
                class_counts[sample.expert_class.value] += 1

        self._class_counts = class_counts
        self._dataset_info = self._read_meta(len(features))
        return (
            np.asarray(features, dtype=float),
            np.asarray(targets, dtype=float),
            np.asarray(groups, dtype=object),
        )

    def _read_meta(self, n_rows: int) -> dict:
        """Метаданные датасета: источник, период, число точек."""
        info = {
            "samples": n_rows,
            "sites": None,
            "period": None,
            "source": "Water Quality Portal (USGS / EPA)",
            "source_url": "https://www.waterqualitydata.us",
        }
        if META_JSON.exists():
            try:
                meta = json.loads(META_JSON.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return info
            info.update({
                "samples": meta.get("samples", n_rows),
                "sites": meta.get("sites"),
                "period": meta.get("period"),
                "source": meta.get("source", info["source"]),
                "source_url": meta.get("source_url", info["source_url"]),
                "fetched_at": meta.get("fetched_at"),
            })
        return info

    # ------------------------------------------------------------------
    # Обучение
    # ------------------------------------------------------------------
    def train(self) -> dict:
        """Обучить модель и вернуть метрики качества."""
        X, y, groups = self.load_dataset()
        cfg = self.config

        # Тестовая выборка формируется по точкам наблюдения: ни одна точка
        # из теста не встречается в обучении, поэтому метрики не завышены
        # повторными измерениями в одном и том же месте.
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state
        )
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]

        # 1. Базовая линейная регрессия — показывает, что зависимость нелинейна.
        kf = GroupKFold(n_splits=cfg.cv_folds)
        linear_cv = cross_val_predict(
            LinearRegression(), X_train, y_train, groups=groups_train, cv=kf
        )

        # 2. Случайный лес — основная модель.
        rf = RandomForestRegressor(
            n_estimators=cfg.n_estimators,
            random_state=cfg.random_state,
            n_jobs=-1,
        )
        rf_cv = cross_val_predict(
            rf, X_train, y_train, groups=groups_train, cv=kf
        )

        started = time.perf_counter()
        rf.fit(X_train, y_train)
        train_time = time.perf_counter() - started

        y_pred = rf.predict(X_test)
        baseline = np.full_like(y_test, y_train.mean())

        started = time.perf_counter()
        rf.predict(X_test)
        predict_time_ms = (time.perf_counter() - started) * 1000 / len(y_test)

        # Согласованность классов ML и экспертной системы на тестовой выборке.
        expert_classes = [
            classify_score(float(value), has_critical_deviation(float(row[0]), float(row[1]), float(row[2])))
            for value, row in zip(y_test, X_test)
        ]
        ml_classes = [
            classify_score(float(value), has_critical_deviation(float(row[0]), float(row[1]), float(row[2])))
            for value, row in zip(y_pred, X_test)
        ]
        agreement = float(np.mean([a == b for a, b in zip(expert_classes, ml_classes)]))

        self.model = rf
        self._linear = LinearRegression().fit(X_train, y_train)
        self._metrics = {
            "model_name": "Случайный лес (200 деревьев)",
            "cv_linear_r2": float(r2_score(y_train, linear_cv)),
            "cv_linear_mae": float(mean_absolute_error(y_train, linear_cv)),
            "cv_r2": float(r2_score(y_train, rf_cv)),
            "cv_mae": float(mean_absolute_error(y_train, rf_cv)),
            "test_r2": float(r2_score(y_test, y_pred)),
            "test_mae": float(mean_absolute_error(y_test, y_pred)),
            "baseline_mae": float(mean_absolute_error(y_test, baseline)),
            "agreement": agreement,
            "importances": dict(zip(FEATURE_NAMES, map(float, rf.feature_importances_))),
            "train_time": train_time,
            "predict_time_ms": predict_time_ms,
            "dataset": self._dataset_info,
            "test_size": len(y_test),
            "test_sites": len(set(groups[test_idx])),
            "class_counts": dict(getattr(self, "_class_counts", {})),
        }
        self._is_trained = True
        return self._metrics

    # ------------------------------------------------------------------
    # Прогноз
    # ------------------------------------------------------------------
    def predict(self, sample: WaterSample) -> WaterSample:
        """Предсказать индекс качества и класс для пробы."""
        if not self._is_trained or self.model is None:
            self.train()

        X = np.array([[sample.ph, sample.turbidity, sample.temperature]], dtype=float)
        quality_index = float(self.model.predict(X)[0])
        quality_index = max(0.0, min(100.0, quality_index))

        sample.ml_index = round(quality_index, 1)
        sample.ml_class = classify_score(
            sample.ml_index,
            has_critical_deviation(sample.ph, sample.turbidity, sample.temperature),
        )
        return sample

    # ------------------------------------------------------------------
    # Свойства
    # ------------------------------------------------------------------
    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def metrics(self) -> dict:
        return self._metrics.copy()

    @property
    def dataset_info(self) -> dict:
        return self._dataset_info.copy()

    def get_formula_string(self) -> str:
        """Краткое описание модели для интерфейса."""
        if not self._is_trained or not self._metrics:
            return "Модель не обучена"
        importances = self._metrics["importances"]
        parts = [
            f"{FEATURE_TITLES[name]} {value * 100:.0f} %"
            for name, value in sorted(importances.items(), key=lambda item: -item[1])
        ]
        return "Вклад признаков: " + ", ".join(parts)
