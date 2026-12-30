"""Тесты CSV-хранилища истории измерений."""

from data_store import DataStore
from models import QualityClass, WaterSample


def make_sample(ph=7.2, turbidity=0.8, temperature=18.5) -> WaterSample:
    sample = WaterSample(ph, turbidity, temperature)
    sample.expert_class = QualityClass.EXCELLENT
    sample.expert_score = 100.0
    sample.expert_reasons = ["нет отклонений"]
    sample.ml_index = 99.1
    sample.ml_class = QualityClass.EXCELLENT
    return sample


def test_missing_file_is_empty(tmp_path):
    store = DataStore(str(tmp_path / "missing.csv"))
    assert store.load_all() == []


def test_save_and_load_roundtrip(tmp_path):
    store = DataStore(str(tmp_path / "history.csv"))
    store.save(make_sample(7.2, 0.8, 18.5))
    store.save(make_sample(5.0, 2.0, 15.0))

    loaded = store.load_all()
    assert len(loaded) == 2
    assert loaded[0].ph == 7.2
    assert loaded[1].turbidity == 2.0
    assert loaded[0].expert_class is QualityClass.EXCELLENT
    assert loaded[1].ml_index == 99.1


def test_corrupted_rows_are_skipped(tmp_path):
    path = tmp_path / "history.csv"
    store = DataStore(str(path))
    store.save(make_sample())
    with open(path, "a", encoding="utf-8") as f:
        f.write("bad,row\n")
    store.save(make_sample(6.5, 1.0, 20.0))

    loaded = store.load_all()
    assert len(loaded) == 2
    assert loaded[-1].ph == 6.5


def test_clear_removes_file(tmp_path):
    path = tmp_path / "history.csv"
    store = DataStore(str(path))
    store.save(make_sample())
    assert path.exists()

    store.clear()
    assert not path.exists()
    assert store.load_all() == []
