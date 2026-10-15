import json
from pathlib import Path
from shutil import copyfile

from streamlit.testing.v1 import AppTest


def app(tmp_path: Path) -> AppTest:
    script = copyfile(Path(__file__).parents[1] / "dashboard.py", tmp_path / "dashboard.py")
    return AppTest.from_file(str(script), default_timeout=15).run()


def test_dashboard_switches_between_finalists(tmp_path: Path) -> None:
    metrics = {
        "LR": {
            "n": 400,
            "k": 2,
            "tp": 1,
            "fp": 1,
            "fn": 1,
            "recall": 0.5,
            "precision": 0.5,
            "ap": 0.4,
        },
        "CatBoost": {
            "n": 400,
            "k": 2,
            "tp": 2,
            "fp": 0,
            "fn": 0,
            "recall": 1.0,
            "precision": 1.0,
            "ap": 1.0,
        },
    }
    report = {
        "winner": "CatBoost",
        "validation": metrics,
        "test": metrics,
        "overlap": {"both": 1, "only_lr": 0, "only_cb": 1, "neither": 0},
        "errors": {model: [{"band": "0+", **row}] for model, row in metrics.items()},
    }
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/results.json").write_text(json.dumps(report))
    view = app(tmp_path)
    assert not view.exception and not view.error
    assert view.selectbox[0].value == "CatBoost"
    assert view.metric[0].value == "100,0%"
    assert len(view.dataframe[0].value) == 4
    view.selectbox[0].select("LR").run()
    assert not view.exception and not view.error
    assert view.metric[0].value == "50,0%"
    assert view.metric[2].value == "1"


def test_dashboard_missing_and_incomplete_report(tmp_path: Path) -> None:
    view = app(tmp_path)
    assert not view.exception and view.info
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/results.json").write_text("{}")
    view.run()
    assert not view.exception and view.error
