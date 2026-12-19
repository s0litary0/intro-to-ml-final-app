# Will the team hit its target?

**Live app → [intro-to-ml-final-app-group-32.streamlit.app](https://intro-to-ml-final-app-group-32.streamlit.app/)** (opens without login, works on a phone)

A web app that predicts how productive a garment factory team will be on a given working day.
It is the final project of Group 32 for the Introduction to Machine Learning course.

## The problem

Garment factory managers set a daily productivity target for every team, but real output often
differs from it. If a manager could see in the morning which teams are likely to fall short, they
could send extra workers or fix problems before the day is lost. The app uses only information
that is already known at the start of the day.

**What we predict.** `actual_productivity`, the share of planned work a team really delivers in
a day. In the data it ranges from 0.23 to 1.12 with a mean of 0.735, so this is a regression task.

**Data.** [Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/dataset/597)
(UCI #597). 1,197 team-days from one factory, recorded from January to March 2015.

## How to use the app

1. Open the live app.
2. Press **Sewing example** or **Finishing example** to fill in a real day from the data, or enter your own values.
3. Choose a model. KNN is selected by default because it scored best.
4. Press **Predict**. The app shows the predicted productivity and whether the team is likely to meet its target.

| Input | Meaning |
| --- | --- |
| Department | Sewing or finishing |
| Team number | Team 1 to 12 |
| Workers | Number of workers in the team that day |
| Date, day of week, week of month | When the work happens (the factory did not work on Fridays) |
| Target productivity | Share of planned work the management expects |
| SMV | Standard minutes allowed for one task, a measure of garment complexity |
| WIP | Unfinished items waiting for the team (not recorded for finishing) |
| Overtime | Total overtime of the team, in minutes |
| Incentive | Bonus paid to the team, in Bangladeshi taka |
| Idle time, idle workers | How long work stopped and how many workers were idle |
| Style changes | How many times the team switched to a different garment style |

## The model

All preprocessing lives in one scikit-learn `Pipeline` (`preprocessing.py`), so the app passes raw
inputs and the pipeline does the rest.

* Missing `wip` values (506 rows, all finishing teams) are set to 0, with a `wip_missing` flag.
* `incentive` and `wip` are log-transformed because they are very skewed.
* New features are the month and a flag for days with idle time.
* Department, day, week of month and team are one-hot encoded.
* Numeric features are scaled with `StandardScaler`, fitted on the training data only.

We compared three models on an 80/20 split (`random_state=42`) with 5-fold cross-validation on the
training set. These are the numbers the app shows under "How accurate are the models?".

| Model | Test R² | Test MAE | 5-fold CV R² |
| --- | --- | --- | --- |
| **KNN (k = 5)** | **0.416** | **0.084** | **0.350** |
| Decision Tree (depth 5) | 0.373 | 0.088 | 0.338 |
| Linear Regression (baseline) | 0.235 | 0.104 | 0.254 |

In plain words, the KNN prediction is off by about 0.084 productivity points on average, roughly
11% of a typical day, against 0.104 for the linear baseline.

**Limitations.** The model explains about 40% of the variation, so most of what drives a day is not
in the data (for example, attendance). Finishing teams are much harder to predict than sewing
teams. The split is random, while the data is a daily time series, so the score may be lower for
future days.

## Run it on your computer

Python 3.12 or newer is needed.

```bash
pip install -r requirements.txt
streamlit run app.py
```

To check that the app works before a demo, run the smoke tests.

```bash
pip install pytest
pytest
```

## Retrain the models

The trained models are already saved in `models/bundle.joblib`, and the app only loads them.
To rebuild them, download the CSV from UCI into a `data/` folder and run `python train.py`.
Keep the same scikit-learn version in `requirements.txt` as the one used for training
(the saved models were made with scikit-learn 1.9.1).

## Deployment

The app runs on Streamlit Community Cloud from the `main` branch of this repository, with
`app.py` as the main file and Python 3.12.

## Project structure

```
app.py               Streamlit app (inputs, Predict button, result)
preprocessing.py     Feature engineering and the scikit-learn Pipeline
train.py             Trains the three models and saves models/bundle.joblib
models/bundle.joblib Saved pipelines and their test metrics
tests/test_app.py    Smoke tests for the app
requirements.txt     Library versions for deployment
```

## Team

Group 32. Kamilla Rinatkyzy, Sultanmakhmut Baibolov, Nursultan Nurakynov.
