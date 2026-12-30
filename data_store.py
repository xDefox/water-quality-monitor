"""Хранилище измерений качества воды (CSV)."""

from __future__ import annotations

import csv
import os
from typing import List

from models import WaterSample


class DataStore:
    """Работа с историей измерений в CSV-файле."""

    def __init__(self, path: str = "water_quality_history.csv"):
        self.path = path
        self._fieldnames: List[str] = [
            "timestamp", "ph", "turbidity", "temperature",
            "expert_class", "expert_score", "expert_details",
            "ml_index", "ml_class"
        ]

    def _get_fields(self, sample: WaterSample) -> List[str]:
        """Получить список всех возможных полей для сохранения."""
        base = ["timestamp", "ph", "turbidity", "temperature"]
        extras = [
            "expert_class", "expert_score", "expert_details",
            "ml_index", "ml_class"
        ]
        all_fields = set(base + extras)
        dict_fields = set(sample.to_dict().keys())
        self._fieldnames = sorted(list(all_fields | dict_fields))
        return self._fieldnames

    def save(self, sample: WaterSample) -> None:
        """Добавить одну запись в конец файла."""
        file_exists = os.path.isfile(self.path) and os.path.getsize(self.path) > 0
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._get_fields(sample))
            if not file_exists:
                writer.writeheader()
            writer.writerow(sample.to_dict())

    def load_all(self) -> List[WaterSample]:
        """Загрузить все измерения из файла."""
        samples: List[WaterSample] = []
        if not os.path.isfile(self.path):
            return samples
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    samples.append(WaterSample.from_dict(row))
                except (ValueError, KeyError, TypeError):
                    # пропускаем повреждённую или неполную запись
                    continue
        return samples

    def clear(self) -> None:
        """Очистить файл истории."""
        if os.path.isfile(self.path):
            os.remove(self.path)