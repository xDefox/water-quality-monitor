"""Модели данных системы мониторинга качества воды."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Optional


class QualityClass(Enum):
    """Классы качества воды."""

    EXCELLENT = "Отлично"
    GOOD = "Хорошо"
    POOR = "Плохо"

    @property
    def color(self) -> str:
        """Цвет для отображения в интерфейсе."""
        return {
            QualityClass.EXCELLENT: "#2ecc71",  # зелёный
            QualityClass.GOOD: "#f1c40f",       # жёлтый
            QualityClass.POOR: "#e74c3c",       # красный
        }[self]

    @property
    def icon(self) -> str:
        return {
            QualityClass.EXCELLENT: "✅",
            QualityClass.GOOD: "⚠️",
            QualityClass.POOR: "❌",
        }[self]


@dataclass
class WaterSample:
    """Одна проба воды с показаниями датчиков."""

    ph: float
    turbidity: float  # NTU
    temperature: float  # °C
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    expert_class: Optional[QualityClass] = None
    expert_score: Optional[float] = None          # 0-100 итоговая оценка эксперта
    expert_details: list[dict] = field(default_factory=list)  # детали по каждому параметру
    expert_reasons: list[str] = field(default_factory=list)
    ml_index: Optional[float] = None
    ml_class: Optional[QualityClass] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "ph": self.ph,
            "turbidity": self.turbidity,
            "temperature": self.temperature,
            "expert_class": self.expert_class.value if self.expert_class else "",
            "expert_score": round(self.expert_score, 1) if self.expert_score is not None else "",
            "expert_reasons": "; ".join(self.expert_reasons),
            "ml_index": round(self.ml_index, 1) if self.ml_index is not None else "",
            "ml_class": self.ml_class.value if self.ml_class else "",
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WaterSample":
        sample = cls(
            ph=float(d["ph"]),
            turbidity=float(d["turbidity"]),
            temperature=float(d["temperature"]),
            timestamp=str(d.get("timestamp", "")),
        )
        ec = str(d.get("expert_class", "")).strip()
        sample.expert_class = QualityClass(ec) if ec else None
        es = d.get("expert_score", "")
        sample.expert_score = float(es) if es not in (None, "") else None
        sample.expert_reasons = [r for r in str(d.get("expert_reasons", "")).split("; ") if r]
        mi = d.get("ml_index", "")
        sample.ml_index = float(mi) if mi not in (None, "") else None
        mc = str(d.get("ml_class", "")).strip()
        sample.ml_class = QualityClass(mc) if mc else None
        return sample


# Пороги перевода интегральной оценки (0-100) в класс качества.
# Используются и экспертной системой, и ML-моделью — единая шкала.
POOR_SCORE = 50.0          # ниже — «Плохо»
EXCELLENT_SCORE = 85.0     # выше — «Отлично»


def classify_score(score: float, has_critical: bool = False) -> QualityClass:
    """Перевести интегральную оценку в класс качества."""
    if has_critical or score < POOR_SCORE:
        return QualityClass.POOR
    if score < EXCELLENT_SCORE:
        return QualityClass.GOOD
    return QualityClass.EXCELLENT


def has_critical_deviation(ph: float, turbidity: float, temperature: float) -> bool:
    """Есть ли хотя бы одно отклонение за пределы допустимых норм."""
    return (
        ph < PH_MIN or ph > PH_MAX
        or turbidity < 0.0 or turbidity > TURBIDITY_MAX
        or temperature < TEMP_MIN or temperature > TEMP_MAX
    )


# Допустимые и идеальные диапазоны параметров (для пресной питьевой воды).
PH_MIN, PH_MAX = 6.0, 9.0          # допустимый диапазон pH
PH_IDEAL_MIN, PH_IDEAL_MAX = 6.5, 8.5  # идеальный диапазон pH
TURBIDITY_MAX = 5.0                # допустимая мутность, NTU
TURBIDITY_IDEAL_MAX = 1.0          # идеальная мутность, NTU
TEMP_MIN, TEMP_MAX = 1.0, 30.0     # допустимая температура, °C
TEMP_IDEAL_MIN, TEMP_IDEAL_MAX = 5.0, 25.0  # идеальная температура, °C
