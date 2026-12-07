"""Annotation tool for the TechPulse AI gold set.

Two annotators label the same 600 comments independently. Each one runs

    streamlit run annotate.py

picks their annotator id (A or B) in the sidebar and labels every comment as
Negative, Neutral or Positive. Progress is written to
``gold_labeled_<id>.csv`` after every click, so the session can be interrupted
at any point.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

SAMPLE_PATH = Path("gold_sample_600.csv")
LABELS = ["Negative", "Neutral", "Positive"]

st.set_page_config(page_title="TechPulse AI | Gold set annotation", layout="centered")
st.title("Gold set annotation")
st.caption("Label each comment by the sentiment its author expresses about the "
           "technology being discussed.")

annotator = st.sidebar.radio("Annotator", ["A", "B"])
output_path = Path(f"gold_labeled_{annotator}.csv")
column = f"label_annotator_{annotator.lower()}"

sample = pd.read_csv(SAMPLE_PATH)
if column not in sample.columns:
    sample[column] = ""

if output_path.exists():
    done = pd.read_csv(output_path)
    sample = sample.drop(columns=[column]).merge(
        done[["comment_id", column]], on="comment_id", how="left")
    sample[column] = sample[column].fillna("")

pending = sample[sample[column].isin(["", "nan"]) | sample[column].isna()]
st.sidebar.metric("Labelled", f"{len(sample) - len(pending)} / {len(sample)}")
st.sidebar.progress((len(sample) - len(pending)) / max(len(sample), 1))

if pending.empty:
    st.success("Every comment in the sample has been labelled. Thank you.")
    st.stop()

current = pending.iloc[0]
st.write(f"**Comment {current['comment_id']}** "
         f"({current['source']}, topic: {current['product_topic']})")
st.info(current["text"])
st.caption("The VADER label is hidden on purpose so that the human label is independent.")


def save(label):
    sample.loc[sample["comment_id"] == current["comment_id"], column] = label
    sample[["comment_id", column]].to_csv(output_path, index=False, encoding="utf-8-sig")
    st.rerun()


columns = st.columns(3)
if columns[0].button("Negative", use_container_width=True):
    save("Negative")
if columns[1].button("Neutral", use_container_width=True):
    save("Neutral")
if columns[2].button("Positive", use_container_width=True):
    save("Positive")

st.caption("Shortcut: press 1 for Negative, 2 for Neutral and 3 for Positive.")
