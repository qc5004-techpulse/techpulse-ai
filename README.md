# TechPulse AI

Consumer-sentiment analysis product for technology discussions, built for
QC5004 Applied Artificial Intelligence (CA1, Task 1).

## What is in this repository

| File | Purpose |
| --- | --- |
| `QC5004_Task1_TechPulse_AI.ipynb` | The complete pipeline: data collection, labelling, preprocessing, feature engineering, model tuning, cross-validation, calibration, evaluation, deployment tests. Every cell is executed and its output kept. |
| `app.py` | The Streamlit application: live predictor with calibrated probabilities and word-level explanations, insights dashboard with sentiment over time, live fetch of new comments, batch CSV analysis. |
| `techpulse_core.py` | Shared text utilities (HTML cleaning, contraction handling, POS-aware lemmatisation, handcrafted features) used by both the notebook and the app. |
| `collect_data.py` | The two collectors: Hacker News Algolia API (date-window pagination) and the Reddit Arctic Shift archive (cursor pagination). |
| `annotate.py` | Annotation tool for the 600-comment gold set (two independent annotators). |
| `gold_eval.py` | Cohen's kappa and gold-set evaluation of VADER and of the trained model. |
| `requirements.txt` | Dependencies of the deployed app. |
| `requirements-notebook.txt` | Extra dependencies for running the notebook. |
| `run_metrics.json` | Every number used in the report, written by the notebook in one run. |

## Running the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs `techpulse_model.joblib` and `techpulse_processed_data.csv`, both
produced by the notebook.

## Deploying permanently on Streamlit Community Cloud

1. Create a GitHub repository and push the files listed above (the notebook, the
   `.py` files, `requirements.txt`, `techpulse_model.joblib` and
   `techpulse_processed_data.csv`).
2. Sign in at <https://share.streamlit.io> with the GitHub account.
3. Choose *New app*, pick the repository and branch, set the main file to
   `app.py`, and deploy.
4. Streamlit installs `requirements.txt` and serves the app on a permanent
   `*.streamlit.app` address.

## Data sources

* Hacker News Algolia search API - <https://hn.algolia.com/api>
* Arctic Shift Reddit archive - <https://arctic-shift.photon-reddit.com>

Both are public endpoints; no credentials are required. Only the comment text,
the topic, the source and the timestamp are stored. Author names are not kept in
the dataset.

## Gold set

`gold_sample_600.csv` holds 600 comments sampled evenly across the three
classes. Two annotators label it independently:

```bash
streamlit run annotate.py     # each annotator picks A or B in the sidebar
python3 gold_eval.py          # Cohen's kappa plus VADER and model accuracy
```
