"""Загрузка реальных данных мониторинга качества воды из Water Quality Portal.

Water Quality Portal (WQP) — совместный проект USGS, EPA и NWQMC, который
объединяет результаты измерений более 1500 организаций. Скрипт скачивает
результаты полевых измерений pH, мутности и температуры, сводит их в одну
таблицу «одна проба — одна строка» и сохраняет CSV для обучения модели.

Пример запуска:
    ./venv/bin/python fetch_real_data.py
    ./venv/bin/python fetch_real_data.py --state US:36 --start 2020-01-01 --end 2026-12-31

Требуется только стандартная библиотека Python и доступ в интернет.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://www.waterqualitydata.us/data/Result/search"
DEFAULT_STATE = "US:36"          # штат Нью-Йорк
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2026-12-31"
OUT_CSV = Path(__file__).parent / "data" / "water_quality_samples.csv"
OUT_META = Path(__file__).parent / "data" / "dataset_meta.json"

CHARACTERISTICS = {
    "pH": "ph",
    "Turbidity": "turbidity",
    "Temperature, water": "temperature",
}
# Единицы, которые можно сравнивать между собой без пересчёта.
# Пустая единица у pH и температуры означает безразмерное значение / °C.
ALLOWED_UNITS = {
    "ph": {"", "None", "std units", "std*^*^*^*^*"},
    "turbidity": {"NTU", "FTU", "FNU"},
    "temperature": {"", "None", "deg C"},
}
# Физически осмысленные границы: отсекают опечатки и ошибки лабораторий.
LIMITS = {
    "ph": (0.0, 14.0),
    "turbidity": (0.0, 1000.0),
    "temperature": (-3.0, 45.0),
}


def build_url(state: str, start: str, end: str) -> str:
    """Собрать URL запроса к WQP.

    API принимает даты в формате MM-DD-YYYY, а в интерфейсе проекта
    используются привычные даты ISO (YYYY-MM-DD).
    """
    def to_api(value: str) -> str:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%m-%d-%Y")

    params = [
        ("statecode", state),
        ("startDateLo", to_api(start)),
        ("startDateHi", to_api(end)),
        ("mimeType", "csv"),
        ("zip", "yes"),
    ]
    for name in CHARACTERISTICS:
        params.append(("characteristicName", name))
    return f"{API_URL}?{urllib.parse.urlencode(params, quote_via=urllib.parse.quote)}"


def download(url: str) -> bytes:
    """Скачать архив с результатами."""
    print(f"Запрос к WQP: {url}", file=sys.stderr)
    request = urllib.request.Request(url, headers={"User-Agent": "water-quality-monitor/1.0"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return response.read()


def read_rows(raw: bytes):
    """Прочитать CSV из zip-архива и вернуть только нужные характеристики."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        text = archive.read(name).decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        characteristic = row.get("CharacteristicName", "").strip()
        key = CHARACTERISTICS.get(characteristic)
        if key is None:
            continue
        unit = (row.get("ResultMeasure/MeasureUnitCode") or "").strip()
        if unit not in ALLOWED_UNITS[key]:
            continue
        try:
            value = float(row.get("ResultMeasureValue") or "")
        except ValueError:
            continue
        low, high = LIMITS[key]
        if not (low <= value <= high):
            continue
        site = (row.get("MonitoringLocationIdentifier") or "").strip()
        date = (row.get("ActivityStartDate") or "").strip()
        time = (row.get("ActivityStartTime/Time") or "").strip()
        if not site or not date:
            continue
        yield site, date, time, key, value


def aggregate(rows) -> dict[tuple[str, str], dict]:
    """Сгруппировать измерения по точке и дате (одна съёмка — одна проба)."""
    groups: dict[tuple[str, str], dict] = defaultdict(lambda: {"values": defaultdict(list), "time": ""})
    for site, date, time, key, value in rows:
        group = groups[(site, date)]
        group["values"][key].append(value)
        if time and not group["time"]:
            group["time"] = time
    return groups


def to_samples(groups: dict) -> list[dict]:
    """Оставить только полные пробы (есть все три показателя)."""
    samples = []
    for (site, date), group in groups.items():
        values = group["values"]
        if any(not values.get(key) for key in LIMITS):
            continue
        samples.append({
            "timestamp": f"{date} {group['time'] or '00:00'}".strip(),
            "site_id": site,
            "ph": round(statistics.fmean(values["ph"]), 3),
            "turbidity": round(statistics.fmean(values["turbidity"]), 3),
            "temperature": round(statistics.fmean(values["temperature"]), 2),
        })
    samples.sort(key=lambda item: (item["timestamp"], item["site_id"]))
    return samples


def save(samples: list[dict], state: str, start: str, end: str) -> None:
    """Сохранить датасет и метаданные."""
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "site_id", "ph", "turbidity", "temperature"])
        writer.writeheader()
        writer.writerows(samples)

    sites = {item["site_id"] for item in samples}
    years = sorted({item["timestamp"][:4] for item in samples})
    meta = {
        "source": "Water Quality Portal (USGS / EPA / NWQMC)",
        "source_url": "https://www.waterqualitydata.us",
        "request_url": build_url(state, start, end),
        "state": state,
        "period": {"start": start, "end": end},
        "years": years,
        "samples": len(samples),
        "sites": len(sites),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "parameters": {
            "ph": "водородный показатель, ед. pH",
            "turbidity": "мутность, NTU (FTU/FNU приведены как эквивалент)",
            "temperature": "температура воды, °C",
        },
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено {len(samples)} проб с {len(sites)} точек за {years[0]}–{years[-1]}")
    print(f"Файл: {OUT_CSV}")
    print(f"Метаданные: {OUT_META}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка реальных данных WQP")
    parser.add_argument("--state", default=DEFAULT_STATE, help="код штата, например US:36")
    parser.add_argument("--start", default=DEFAULT_START, help="начало периода, ГГГГ-ММ-ДД")
    parser.add_argument("--end", default=DEFAULT_END, help="конец периода, ГГГГ-ММ-ДД")
    args = parser.parse_args()

    url = build_url(args.state, args.start, args.end)
    with tempfile.TemporaryDirectory() as tmp:
        print(f"Временный каталог: {tmp}", file=sys.stderr)
        raw = download(url)
    groups = aggregate(read_rows(raw))
    samples = to_samples(groups)
    if not samples:
        raise SystemExit("Не удалось получить ни одной полной пробы")
    save(samples, args.state, args.start, args.end)


if __name__ == "__main__":
    main()
