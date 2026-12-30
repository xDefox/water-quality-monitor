"""Тесты загрузчика реальных данных (без обращения к сети)."""

import urllib.parse

import fetch_real_data as fetch


def test_api_url_uses_required_format():
    url = fetch.build_url("US:36", "2020-01-01", "2026-12-31")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    # WQP ждёт MM-DD-YYYY, а в проекте даты задаются в ISO.
    assert query["startDateLo"] == ["01-01-2020"]
    assert query["startDateHi"] == ["12-31-2026"]
    assert query["mimeType"] == ["csv"]
    assert query["zip"] == ["yes"]
    assert set(query["characteristicName"]) == {
        "pH", "Turbidity", "Temperature, water",
    }


def test_aggregate_collects_all_parameters():
    rows = [
        ("site-1", "2026-01-01", "10:00", "ph", 7.0),
        ("site-1", "2026-01-01", "10:00", "turbidity", 2.0),
        ("site-1", "2026-01-01", "10:00", "temperature", 10.0),
        ("site-2", "2026-01-01", "11:00", "ph", 8.0),
    ]
    samples = fetch.to_samples(fetch.aggregate(rows))
    assert len(samples) == 1
    assert samples[0]["ph"] == 7.0
    assert samples[0]["turbidity"] == 2.0
    assert samples[0]["temperature"] == 10.0


def test_average_for_repeated_measurements():
    rows = [
        ("site-1", "2026-01-01", "", "ph", 7.0),
        ("site-1", "2026-01-01", "", "ph", 7.2),
        ("site-1", "2026-01-01", "", "turbidity", 1.0),
        ("site-1", "2026-01-01", "", "temperature", 12.0),
    ]
    samples = fetch.to_samples(fetch.aggregate(rows))
    assert samples[0]["ph"] == 7.1
