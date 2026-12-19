"""Smoke tests for the Streamlit app. Run with: pytest"""
import datetime as dt
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def predicted_value(at):
    header = next(h.value for h in at.subheader if h.value.startswith("Predicted"))
    return float(header.split(":")[1].strip().rstrip("%")) / 100


def test_app_starts_with_title_and_knn_selected():
    at = run_app()
    assert at.title[0].value == "Will the team hit its target?"
    model_box = next(s for s in at.selectbox if s.label == "Model")
    assert model_box.value == "KNN"


def test_predict_sewing_example():
    at = run_app()
    button(at, "Predict").click().run()
    assert not at.exception
    assert 0 < predicted_value(at) < 1.5


def test_predict_finishing_example():
    at = run_app()
    button(at, "Finishing example").click().run()
    button(at, "Predict").click().run()
    assert not at.exception
    assert 0 < predicted_value(at) < 1.5


def test_every_model_predicts():
    at = run_app()
    model_box = next(s for s in at.selectbox if s.label == "Model")
    for name in model_box.options:
        model_box.set_value(name).run()
        button(at, "Predict").click().run()
        assert not at.exception
        assert 0 < predicted_value(at) < 1.5


def test_friday_is_mapped_to_thursday():
    at = run_app()
    at.date_input(key="date").set_value(dt.date(2015, 1, 16)).run()
    assert at.session_state.day == "Thursday"
    assert at.session_state.quarter == "Quarter3"
    button(at, "Predict").click().run()
    assert not at.exception


def test_changed_inputs_hide_old_result():
    at = run_app()
    button(at, "Predict").click().run()
    at.slider(key="targeted_productivity").set_value(50).run()
    assert any("Inputs have changed" in i.value for i in at.info)
