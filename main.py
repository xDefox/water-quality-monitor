"""Главное окно приложения (Flet 1.1.4).

Система мониторинга качества воды:
- ввод показаний pH, мутности и температуры;
- экспертная система на продукционных правилах;
- ML-прогноз (случайный лес), обученный на реальных данных WQP;
- история измерений и мини-диаграммы динамики.
"""

import flet as ft

from data_store import DataStore
from expert_system import WaterExpertSystem
from ml_model import WaterQualityModel, FEATURE_TITLES
from models import QualityClass, WaterSample


def main(page: ft.Page):
    """Главная функция приложения для Flet."""
    # === Логика ===
    store = DataStore("water_quality_history.csv")
    expert = WaterExpertSystem()
    model = WaterQualityModel()
    metrics = model.train()
    history = store.load_all()
    MAX_POINTS = 20
    MAX_HISTORY_ROWS = 50

    def collect_chart_data():
        ph, turb, temp = [], [], []
        for s in history[-MAX_POINTS:]:
            ph.append(s.ph)
            turb.append(s.turbidity)
            temp.append(s.temperature)
        return ph, turb, temp

    # === Элементы ввода ===
    ph_input = ft.TextField(label="pH", width=110, keyboard_type=ft.KeyboardType.NUMBER)
    turbidity_input = ft.TextField(label="Мутность, NTU", width=130, keyboard_type=ft.KeyboardType.NUMBER)
    temperature_input = ft.TextField(label="Температура, °C", width=130, keyboard_type=ft.KeyboardType.NUMBER)

    # === Элементы отображения ===
    expert_text = ft.Text("Результат появится после анализа", size=16, color=ft.Colors.GREY)
    ml_text = ft.Text("—", size=16, color=ft.Colors.GREY)
    dev_text = ft.Text("", size=14, color=ft.Colors.GREY)
    reasons_text = ft.Text("", size=12, color=ft.Colors.WHITE_70)

    importances = metrics["importances"]
    top_features = ", ".join(
        f"{FEATURE_TITLES[name]} {value * 100:.0f} %"
        for name, value in sorted(importances.items(), key=lambda item: -item[1])
    )
    model_info = ft.Text(
        f"{metrics['model_name']} · R² (CV) = {metrics['cv_r2']:.3f}, "
        f"MAE = {metrics['cv_mae']:.2f} · согласие с экспертом {metrics['agreement'] * 100:.1f} %\n"
        f"Вклад признаков: {top_features}",
        size=10,
        color=ft.Colors.GREY,
        width=500,
    )

    dataset = metrics["dataset"]
    period = dataset.get("period") or {}
    year_range = f"{period.get('start', '')[:4]}–{period.get('end', '')[:4]}"
    counts = metrics.get("class_counts", {})
    total = sum(counts.values()) or 1
    dataset_text = ft.Text(
        f"Источник: {dataset.get('source', 'WQP')} · {dataset.get('samples', 0)} проб · "
        f"{dataset.get('sites') or '—'} точек · {year_range}\n"
        f"Классы в выборке: Отлично — {counts.get('Отлично', 0)} "
        f"({counts.get('Отлично', 0) / total * 100:.0f} %), "
        f"Хорошо — {counts.get('Хорошо', 0)} ({counts.get('Хорошо', 0) / total * 100:.0f} %), "
        f"Плохо — {counts.get('Плохо', 0)} ({counts.get('Плохо', 0) / total * 100:.0f} %)",
        size=11,
        color=ft.Colors.WHITE_70,
    )

    # === История: ListView вместо DataTable ===
    def refresh_history_listview():
        """Обновить ListView с историей в history_box."""
        lv = history_box.content.controls[1]
        items = []
        for i, h in enumerate(history[-MAX_HISTORY_ROWS:]):
            ml_str = f"{h.ml_index:.1f}" if h.ml_index is not None else "..."
            ml_cls = h.ml_class.value if h.ml_class else "..."
            expert_cls = h.expert_class.value if h.expert_class else "..."
            items.append(
                ft.Text(
                    f"{i + 1}. {h.timestamp} | pH={h.ph:.2f} | мут={h.turbidity:.2f} NTU | "
                    f"t={h.temperature:.2f}°C | {expert_cls} | ML={ml_str} ({ml_cls})",
                    size=12,
                    color=ft.Colors.WHITE,
                )
            )
        if not items:
            items = [ft.Text("История пуста", size=12, color=ft.Colors.GREY)]
        lv.controls = items
        lv.update()

    # === Мини-диаграммы динамики ===
    def build_chart(title, values, unit, color):
        """Столбчатая диаграмма значений (последние измерения)."""
        if not values:
            body = ft.Text("Нет данных", size=11, color=ft.Colors.GREY)
            stats = ft.Text("—", size=10, color=ft.Colors.GREY)
        else:
            vmin, vmax = min(values), max(values)
            span = (vmax - vmin) or 1.0
            bars = [
                ft.Container(
                    width=14,
                    height=8 + 62 * (v - vmin) / span,
                    bgcolor=color,
                    border_radius=3,
                    tooltip=f"{v:.2f} {unit}",
                )
                for v in values
            ]
            body = ft.Row(
                bars,
                spacing=5,
                vertical_alignment=ft.CrossAxisAlignment.END,
            )
            stats = ft.Text(
                f"{vmin:.1f} / {sum(values) / len(values):.1f} / {vmax:.1f} {unit}",
                size=10,
                color=ft.Colors.GREY,
            )
        return ft.Column(
            [ft.Text(title, size=13, weight=ft.FontWeight.BOLD), body, stats],
            spacing=4,
        )

    charts_row = ft.Row(
        spacing=24,
        alignment=ft.MainAxisAlignment.SPACE_AROUND,
    )

    def refresh_charts():
        """Перестроить диаграммы по последним измерениям."""
        ph_vals, turb_vals, temp_vals = collect_chart_data()
        charts_row.controls = [
            build_chart("pH", ph_vals, "pH", ft.Colors.BLUE),
            build_chart("Мутность", turb_vals, "NTU", ft.Colors.AMBER),
            build_chart("Температура", temp_vals, "°C", ft.Colors.RED),
        ]
        try:
            charts_row.update()
        except Exception:
            pass

    # === Обработчики ===
    def on_analyze(e):
        try:
            ph = float(ph_input.value)
            turbidity = float(turbidity_input.value)
            temperature = float(temperature_input.value)
        except (TypeError, ValueError):
            expert_text.value = "❌ Введите корректные числовые значения для всех полей."
            expert_text.color = ft.Colors.RED
            expert_text.update()
            return

        # Проверка допустимых границ ввода
        error = None
        if not (0.0 <= ph <= 14.0):
            error = "pH должен находиться в диапазоне 0–14."
        elif turbidity < 0.0:
            error = "Мутность не может быть отрицательной."
        elif not (0.0 <= temperature <= 100.0):
            error = "Температура должна находиться в диапазоне 0–100 °C."
        if error:
            expert_text.value = f"❌ {error}"
            expert_text.color = ft.Colors.RED
            expert_text.update()
            return

        # Создаём пробу
        sample = WaterSample(ph=ph, turbidity=turbidity, temperature=temperature)

        # Экспертный анализ
        sample = expert.analyze(sample)

        # ML-предсказание
        sample = model.predict(sample)

        # Сохраняем
        store.save(sample)
        history.append(sample)

        # Эксперт
        ec = sample.expert_class
        score = sample.expert_score if sample.expert_score is not None else 0.0
        color_map = {
            QualityClass.EXCELLENT: ft.Colors.GREEN,
            QualityClass.GOOD: ft.Colors.AMBER,
            QualityClass.POOR: ft.Colors.RED,
        }
        expert_text.value = f"Экспертная система: {ec.value if ec else '...'} | Оценка: {score:.1f}/100"
        expert_text.color = color_map.get(ec, ft.Colors.GREY)
        reasons = sample.expert_reasons if sample.expert_reasons else ["Параметры в допустимых диапазонах"]
        reasons_text.value = "Причины:\n" + "\n".join(f"  • {r}" for r in reasons[:4])

        # Текст ML
        ml_index = sample.ml_index
        ml_class = sample.ml_class
        ml_text.value = f"ML-прогноз: индекс {ml_index:.1f} / 100" if ml_index is not None else "ML-прогноз: ..."
        if ml_class is not None:
            ml_text.color = ml_class.color
        if ml_index is not None and sample.expert_score is not None:
            dev = ml_index - sample.expert_score
            match = "класс совпал" if ml_class == ec else "класс не совпал"
            dev_text.value = f"Отклонение от эксперта: {dev:+.1f} · {match}"
            dev_text.color = ft.Colors.GREY if abs(dev) <= 2 else ft.Colors.AMBER
        else:
            dev_text.value = ""

        # Обновляем UI
        expert_text.update()
        ml_text.update()
        dev_text.update()
        reasons_text.update()
        refresh_history_listview()
        refresh_charts()

    def on_clear(e):
        store.clear()
        history.clear()
        expert_text.value = "Результат появится после анализа"
        expert_text.color = ft.Colors.GREY
        ml_text.value = "—"
        ml_text.color = ft.Colors.GREY
        dev_text.value = ""
        reasons_text.value = ""
        expert_text.update()
        ml_text.update()
        dev_text.update()
        reasons_text.update()
        refresh_history_listview()
        refresh_charts()
        page.snack_bar = ft.SnackBar(ft.Text("История очищена"))
        page.snack_bar.open = True
        page.update()

    def fill_example(ph, turbidity, temperature):
        def handler(e):
            ph_input.value = str(ph)
            turbidity_input.value = str(turbidity)
            temperature_input.value = str(temperature)
            ph_input.update()
            turbidity_input.update()
            temperature_input.update()
        return handler

    # === UI построение ===
    # Настройка страницы: скролл и размер
    page.title = "Система мониторинга качества воды"
    page.theme_mode = ft.ThemeMode.DARK
    page.dark_color = ft.Colors.GREY_900
    page.font_family = "Roboto"
    page.window_width = 1200
    page.window_height = 900
    page.scroll = ft.ScrollMode.AUTO
    page.update()

    header = ft.Container(
        ft.Column(
            [
                ft.Text("Система мониторинга качества воды", size=36, weight=ft.FontWeight.BOLD),
                ft.Text(
                    "Экспертная система + машинное обучение: pH, мутность, температура",
                    size=16,
                    color=ft.Colors.AMBER,
                ),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        padding=16,
    )

    input_card = ft.Container(
        ft.Column(
            [
                ft.Text("Ввод данных", size=20, weight=ft.FontWeight.BOLD),
                ft.Row(
                    [ph_input, turbidity_input, temperature_input],
                    spacing=12,
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
                ft.Row(
                    [
                        ft.FilledButton(
                            "Анализировать",
                            color=ft.Colors.WHITE,
                            bgcolor=ft.Colors.BLUE,
                            on_click=on_analyze,
                        ),
                        ft.TextButton("Пример: отлично", on_click=fill_example(7.0, 0.5, 20.0)),
                        ft.TextButton("Пример: хорошо", on_click=fill_example(6.2, 0.8, 18.0)),
                        ft.TextButton("Пример: плохо", on_click=fill_example(5.0, 2.0, 15.0)),
                    ],
                    spacing=8,
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
            ],
            spacing=12,
        ),
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
        alignment=ft.alignment.Alignment(0, 0),
    )

    expert_box = ft.Container(
        ft.Column(
            [
                ft.Text("Экспертная система", size=20, weight=ft.FontWeight.BOLD),
                expert_text,
                reasons_text,
            ],
            spacing=8,
        ),
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
        width=540,
    )

    ml_box = ft.Container(
        ft.Column(
            [
                ft.Text("ML-прогноз (случайный лес)", size=20, weight=ft.FontWeight.BOLD),
                ml_text,
                dev_text,
                model_info,
            ],
            spacing=8,
        ),
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
        width=540,
    )

    dataset_box = ft.Container(
        ft.Column(
            [
                ft.Text("Обучающая выборка", size=20, weight=ft.FontWeight.BOLD),
                dataset_text,
                ft.Text(
                    "Данные полевых измерений Water Quality Portal (USGS / EPA), "
                    "обновляются скриптом fetch_real_data.py",
                    size=10,
                    color=ft.Colors.GREY,
                ),
            ],
            spacing=6,
        ),
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
    )

    # Карточка графиков
    charts_content = ft.Column(
        [
            ft.Text("Динамика параметров (последние измерения)", size=20, weight=ft.FontWeight.BOLD),
            ft.Text("Минимум / среднее / максимум по последним 20 пробам", size=12, color=ft.Colors.AMBER_500),
            charts_row,
        ],
        spacing=8,
    )

    charts_box = ft.Container(
        charts_content,
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
    )

    history_box = ft.Container(
        ft.Column(
            [
                ft.Row(
                    [
                        ft.Text("История измерений", size=20, weight=ft.FontWeight.BOLD),
                        ft.FilledButton("Очистить", color=ft.Colors.WHITE, bgcolor=ft.Colors.RED, on_click=on_clear),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.ListView(
                    expand=True,
                    spacing=8,
                ),
            ],
            spacing=8,
        ),
        border=ft.Border.all(1, ft.Colors.GREY),
        border_radius=12,
        padding=16,
    )

    content = ft.ListView(
        expand=True,
        spacing=16,
        padding=24,
        controls=[
            header,
            input_card,
            ft.Row([expert_box, ml_box], spacing=16, alignment=ft.MainAxisAlignment.CENTER),
            dataset_box,
            charts_box,
            ft.Divider(),
            history_box,
        ]
    )

    page.add(content)
    refresh_history_listview()
    refresh_charts()
    page.update()


if __name__ == "__main__":
    ft.run(main)
