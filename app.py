"""Streamlit app that predicts a garment team's productivity for one day.

The models are trained once by train.py and saved to models/bundle.joblib.
This app only loads them; it never retrains.
"""
import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import CATEGORIES


st.set_page_config(page_title="Garment team productivity")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "models" / "bundle.joblib")


bundle = load_bundle()

# The factory did not work on Fridays, so the data has no Friday rows.
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]
DEFAULT_MODEL = "KNN"  # best test and CV score in our comparison
DEPTS = {"sewing": "Sewing", "finishing": "Finishing"}
EXAMPLES = {
    "sewing": dict(
        team=8,
        targeted_productivity=80,
        smv=26.16,
        wip=1108,
        over_time=7080,
        incentive=98,
        idle_time=0.0,
        idle_men=0,
        no_of_style_change=0,
        no_of_workers=59.0,
    ),
    "finishing": dict(
        team=1,
        targeted_productivity=75,
        smv=3.94,
        wip=0,
        over_time=960,
        incentive=0,
        idle_time=0.0,
        idle_men=0,
        no_of_style_change=0,
        no_of_workers=8.0,
    ),
}


def fill_example(dept):
    st.session_state.update(EXAMPLES[dept], department=dept)


def sync_date():
    d = st.session_state.date
    st.session_state.day = d.strftime("%A") if d.strftime("%A") in DAYS else "Thursday"
    st.session_state.quarter = f"Quarter{(d.day - 1) // 7 + 1}"


if "date" not in st.session_state:
    st.session_state.date = dt.date(2015, 2, 15)
    sync_date()
    fill_example("sewing")

st.title("Will the team hit its target?")
st.write(
    "This app predicts the actual productivity of a garment factory team for one working day. "
    "It learned from 1,197 team-days recorded from January to March 2015."
)

st.write("Not sure what to enter? Start with an example.")
a, b = st.columns(2)
a.button("Sewing example", on_click=fill_example, args=("sewing",), width="stretch")
b.button(
    "Finishing example", on_click=fill_example, args=("finishing",), width="stretch"
)

st.header("The team")
c1, c2, c3 = st.columns(3)
department = c1.selectbox(
    "Department",
    list(DEPTS),
    key="department",
    format_func=DEPTS.get,
    help="Finishing teams are smaller and harder to predict than sewing teams",
)
team = c2.selectbox("Team number", CATEGORIES["team"], key="team")
workers = c3.number_input(
    "Workers",
    2.0,
    89.0,
    step=0.5,
    key="no_of_workers",
    help="Number of workers in the team that day",
)

st.header("The day")
c1, c2, c3 = st.columns(3)
date = c1.date_input(
    "Date",
    key="date",
    on_change=sync_date,
    format="DD/MM/YYYY",
    min_value=dt.date(2015, 1, 1),
    max_value=dt.date(2015, 3, 31),
)
day = c2.selectbox("Day of week", DAYS, key="day")
if date.strftime("%A") == "Friday" and day == "Thursday":
    c2.caption("No Fridays in the data, so Thursday is used")
quarter = c3.selectbox(
    "Week of month",
    CATEGORIES["quarter"],
    key="quarter",
    format_func=lambda q: q[-1],
    help="Days 1 to 7 are week 1, days 29 to 31 are week 5",
)

st.header("The work")
target = st.slider(
    "Target productivity",
    5,
    85,
    key="targeted_productivity",
    format="%d%%",
    help="Share of planned work the management expects the team to deliver",
)
finishing = department == "finishing"
c1, c2 = st.columns(2)
smv = c1.number_input(
    "Standard minutes per task (SMV)",
    2.0,
    60.0,
    step=0.5,
    key="smv",
    help="Time allowed for one task; bigger means more complex garments",
)
wip = c2.number_input(
    "Unfinished items (WIP)",
    0,
    25000,
    step=50,
    key="wip",
    disabled=finishing,
    help="Not recorded for the finishing department",
)

over_time = c1.number_input(
    "Overtime, minutes",
    0,
    26000,
    step=60,
    key="over_time",
    help="Total overtime of the whole team",
)
incentive = c2.number_input(
    "Incentive, BDT",
    0,
    3600,
    step=10,
    key="incentive",
    help="Bonus paid to the team, in Bangladeshi taka",
)
idle_time = c1.number_input(
    "Idle time",
    0.0,
    300.0,
    step=0.5,
    key="idle_time",
    help="Minutes the work stopped, for example because of a machine breakdown",
)
idle_men = c2.number_input(
    "Idle workers", 0, 45, key="idle_men", help="Workers who stood idle during the stop"
)
changes = st.radio(
    "Style changes",
    [0, 1, 2],
    key="no_of_style_change",
    horizontal=True,
    help="How many times the team switched to a different garment style",
)

model_names = list(bundle["models"])
name = st.selectbox(
    "Model",
    model_names,
    index=model_names.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_names else 0,
    help="KNN scored best on data the models had not seen",
)

raw = pd.DataFrame(
    [
        {
            "date": date.strftime("%m/%d/%Y"),
            "quarter": quarter,
            "department": department,
            "day": day,
            "team": team,
            "targeted_productivity": target / 100,
            "smv": smv,
            "wip": np.nan if finishing else wip,
            "over_time": over_time,
            "incentive": incentive,
            "idle_time": idle_time,
            "idle_men": idle_men,
            "no_of_style_change": changes,
            "no_of_workers": workers,
        }
    ]
)
inputs = (name, raw.to_json())

if st.button("Predict", type="primary", width="stretch"):
    try:
        value = float(bundle["models"][name].predict(raw)[0])
        st.session_state.result = (inputs, value)
    except Exception as err:
        st.session_state.pop("result", None)
        st.error(f"The model could not make a prediction: {err}")

# Show a result only if it matches what is currently in the form.
result = st.session_state.get("result")
if result and result[0] == inputs:
    value = result[1]
    diff = value * 100 - target
    st.subheader(f"Predicted productivity: {value:.1%}")
    if diff >= 0:
        st.success(
            f"The team is likely to meet its {target}% target ({diff:.1f} points above)."
        )
    else:
        st.warning(
            f"The team is likely to miss its {target}% target ({-diff:.1f} points below)."
        )
    m = bundle["metrics"][name]
    st.caption(
        f"On test data, {name} was off by {m['MAE'] * 100:.1f} points on average "
        f"(R² = {m['R2']:.2f})."
    )
elif result:
    st.info("Inputs have changed. Press Predict to update the result.")
else:
    st.caption("Press Predict to see the result.")

with st.expander("How accurate are the models?"):
    st.table(pd.DataFrame(bundle["metrics"]).T.round(3))
