"""Экспертная система с правилами классификации качества воды (расширенная версия)."""

from models import (
    WaterSample, classify_score,
    PH_MIN, PH_MAX, PH_IDEAL_MIN, PH_IDEAL_MAX,
    TURBIDITY_MAX, TURBIDITY_IDEAL_MAX,
    TEMP_MIN, TEMP_MAX, TEMP_IDEAL_MIN, TEMP_IDEAL_MAX,
)


class WaterExpertSystem:
    """
    Расширенная экспертная система с градациями качества:
    - Отлично: все параметры в идеальных диапазонах
    - Хорошо: параметры в допустимых, но есть отклонения от идеала
    - Плохо: хотя бы один параметр вне допустимых норм
    """

    def __init__(self):
        # Определяем границы для каждого параметра
        self._rules = {
            "ph": {
                "critical_min": PH_MIN,
                "critical_max": PH_MAX,
                "warning_min": PH_IDEAL_MIN,
                "warning_max": PH_IDEAL_MAX,
                "unit": "pH",
                "name": "pH",
            },
            "turbidity": {
                "critical_min": 0.0,
                "critical_max": TURBIDITY_MAX,
                "warning_min": 0.0,
                "warning_max": TURBIDITY_IDEAL_MAX,
                "unit": "NTU",
                "name": "Мутность",
            },
            "temperature": {
                "critical_min": TEMP_MIN,
                "critical_max": TEMP_MAX,
                "warning_min": TEMP_IDEAL_MIN,
                "warning_max": TEMP_IDEAL_MAX,
                "unit": "°C",
                "name": "Температура",
            },
        }

    def analyze(self, sample: WaterSample) -> WaterSample:
        """Анализировать пробу: вернуть класс, оценку (0-100), подробности по каждому параметру."""
        details = []
        scores = []
        has_critical = False
        has_warning = False

        for param in ["ph", "turbidity", "temperature"]:
            value = getattr(sample, param)
            rules = self._rules[param]

            cmin, cmax = rules["critical_min"], rules["critical_max"]
            wmin, wmax = rules["warning_min"], rules["warning_max"]

            # Критическое нарушение — вне допустимых норм
            if value < cmin or value > cmax:
                status = "critical"
                has_critical = True
                score = 0.0
                msg = f"{rules['name']} = {value:.2f} {rules['unit']} — КРИТИЧНО (норма: {cmin}–{cmax})"
            # Предупреждение — в допустимых, но вне идеальных
            elif value < wmin or value > wmax:
                status = "warning"
                has_warning = True
                # Линейная оценка внутри допустимого, но вне идеального
                if value < wmin:
                    score = max(30.0, 70.0 * (value - cmin) / (wmin - cmin))
                else:
                    score = max(30.0, 70.0 * (cmax - value) / (cmax - wmax))
                msg = f"{rules['name']} = {value:.2f} {rules['unit']} — ВНЕ ИДЕАЛА (идеал: {wmin}–{wmax})"
            # Идеально
            else:
                status = "excellent"
                score = 100.0
                msg = f"{rules['name']} = {value:.2f} {rules['unit']} — ИДЕАЛЬНО ({wmin}–{wmax})"

            details.append({
                "param": param,
                "name": rules["name"],
                "value": value,
                "unit": rules["unit"],
                "status": status,
                "score": score,
                "message": msg,
                "ideal_range": f"{wmin}–{wmax}",
                "allowed_range": f"{cmin}–{cmax}",
            })
            scores.append(score)

        # Итоговая оценка: средневзвешенная (можно настроить веса)
        weights = {"ph": 0.4, "turbidity": 0.35, "temperature": 0.25}
        total_score = sum(scores[i] * weights[param] for i, param in enumerate(["ph", "turbidity", "temperature"]))
        total_score = round(total_score, 1)

        # Класс: критическое отклонение или низкая интегральная оценка — «Плохо»,
        # иначе пороги по оценке. Пороговые значения вынесены в models.py,
        # чтобы правила и ML-модель использовали одну шкалу.
        quality_class = classify_score(total_score, has_critical)

        # Сохраняем в пробу
        sample.expert_class = quality_class
        sample.expert_score = total_score
        sample.expert_details = details
        sample.expert_reasons = [d["message"] for d in details if d["status"] != "excellent"]

        return sample