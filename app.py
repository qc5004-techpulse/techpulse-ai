"""TechPulse AI - Streamlit front end for the sentiment classifier.

The application loads the artefacts written by the notebook, applies the same
preprocessing and feature blocks that were used for training, and exposes four
modules: a live predictor with calibrated probabilities and word-level
explanations, an insights dashboard with sentiment over time, a live fetch of
new comments, and a batch CSV analyser.
"""

import io

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.sparse import csr_matrix, hstack, vstack

import techpulse_core as core

GROUP_MEMBERS = "QC5004 Group"

st.set_page_config(page_title="TechPulse AI | Sentiment Analyzer", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load the trained bundle and the processed dataset once per session."""
    bundle = joblib.load("techpulse_model.joblib")
    data = pd.read_csv("techpulse_processed_data.csv")
    return bundle, data


bundle, data = load_artifacts()
model = bundle["model"]
explainer = bundle["explainer"]
LABELS = bundle["labels"]

WORD_NAMES = list(bundle["word_tfidf"].get_feature_names_out())
CHAR_NAMES = []
if "char_tfidf" in bundle:
    try:
        CHAR_NAMES = list(bundle["char_tfidf"].get_feature_names_out())
    except Exception:
        CHAR_NAMES = []
HANDCRAFTED_NAMES = list(core.HANDCRAFTED_NAMES) if "scaler" in bundle else []
FEATURE_NAMES = WORD_NAMES + CHAR_NAMES + HANDCRAFTED_NAMES


def featurize(text):
    """Reproduce the training feature blocks for one comment."""
    cleaned = core.preprocess_text(text)
    blocks = [bundle["word_tfidf"].transform([cleaned])]
    if "char_tfidf" in bundle:
        blocks.append(bundle["char_tfidf"].transform([cleaned]))
    if "scaler" in bundle:
        blocks.append(csr_matrix(bundle["scaler"].transform(core.handcrafted_features([text]))))
    return hstack(blocks).tocsr(), cleaned


def predict_with_probabilities(texts):
    """Return calibrated probabilities for a list of comments.

    Each comment becomes one row, so the per-comment feature blocks are stacked
    vertically. Stacking them horizontally would merge the feature blocks of
    every comment into a single row and the classifier would then receive the
    wrong number of features for anything but a single comment.
    """
    matrix = vstack([featurize(text)[0] for text in texts]).tocsr()
    probabilities = model.predict_proba(matrix)
    return probabilities, matrix


def top_contributors(matrix, class_index, k=8):
    """Words that pushed a single prediction towards the given class."""
    weights = explainer.coef_[class_index]
    contributions = matrix.multiply(weights).tocsr()
    row = np.asarray(contributions.sum(axis=1)).ravel()
    if not row.size:
        return []
    single = np.asarray(contributions[0].todense()).ravel()
    order = np.argsort(single)[::-1][:k]
    return [(FEATURE_NAMES[i], float(single[i])) for i in order if single[i] > 0]


st.title("TechPulse AI: Consumer Sentiment & Product Analyzer")
st.caption("Group project for QC5004 Applied Artificial Intelligence, "
           "CA1, Task 1.")
st.markdown(
    "Trained on **real Hacker News and Reddit technology discussions** collected by the "
    "group's own scrapers, using TF-IDF features, linear classifiers and sentence embeddings."
)
st.divider()

tab_predict, tab_insights, tab_live, tab_batch = st.tabs(
    ["Live Predictor", "Insights Dashboard", "Live Fetch", "Batch CSV"]
)

# ---------------------------------------------------------------------------
# 1. Live predictor
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Analyse any consumer review or technology opinion")
    user_input = st.text_area(
        "Review text",
        value=("The battery life on this laptop is amazing, it easily lasts 15 hours "
               "and the screen is great."),
        height=120,
    )

    if st.button("Analyse sentiment", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            probabilities, matrix = predict_with_probabilities([user_input])
            row = probabilities[0]
            predicted = LABELS[int(np.argmax(row))]

            col_left, col_right = st.columns([1, 2])
            with col_left:
                if predicted == "Positive":
                    st.success(f"### Predicted sentiment: {predicted}")
                elif predicted == "Negative":
                    st.error(f"### Predicted sentiment: {predicted}")
                else:
                    st.info(f"### Predicted sentiment: {predicted}")
                st.metric("Model confidence", f"{row.max() * 100:.1f}%")
                st.caption(f"Processed tokens: `{featurize(user_input)[1]}`")

            with col_right:
                st.write("**Calibrated class probabilities**")
                st.bar_chart(pd.DataFrame({"Probability": row}, index=LABELS))

                st.write("**Words behind this prediction**")
                for class_index, label in enumerate(LABELS):
                    words = top_contributors(matrix, class_index, k=6)
                    if words:
                        st.write(f"*{label}*: " + ", ".join(
                            f"`{word}` ({value:.2f})" for word, value in words))

# ---------------------------------------------------------------------------
# 2. Insights dashboard
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader("Consumer sentiment across technology topics")
    control_left, control_mid, control_right = st.columns(3)
    topics = ["All topics"] + sorted(data["product_topic"].unique().tolist())
    sources = ["All sources"] + sorted(data["source"].unique().tolist())
    selected_topic = control_left.selectbox("Topic", topics)
    selected_source = control_mid.selectbox("Source", sources)
    granularity = control_right.selectbox("Time granularity", ["Month", "Quarter", "Year"])

    filtered = data.copy()
    if selected_topic != "All topics":
        filtered = filtered[filtered["product_topic"] == selected_topic]
    if selected_source != "All sources":
        filtered = filtered[filtered["source"] == selected_source]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Comments analysed", f"{len(filtered):,}")
    m2.metric("Positive", f"{(filtered['sentiment'] == 'Positive').mean() * 100:.1f}%")
    m3.metric("Negative", f"{(filtered['sentiment'] == 'Negative').mean() * 100:.1f}%")
    m4.metric("Neutral", f"{(filtered['sentiment'] == 'Neutral').mean() * 100:.1f}%")

    dated = filtered.dropna(subset=["created_at_dt"]).copy()
    if len(dated):
        freq = {"Month": "M", "Quarter": "Q", "Year": "Y"}[granularity]
        dated["period"] = pd.to_datetime(dated["created_at_dt"]).dt.to_period(freq).dt.to_timestamp()
        if selected_topic == "All topics":
            trend = (dated.pivot_table(index="period", columns="product_topic",
                                       values="comment_id", aggfunc="count")
                     .fillna(0).sort_index())
            st.write("**Comments per topic over time**")
            st.line_chart(trend)
            st.caption("Volume over time per topic.")
        else:
            trend = (dated.groupby(["period", "sentiment"]).size()
                     .unstack(fill_value=0).sort_index())
            st.write("**Sentiment over time**")
            st.line_chart(trend)

    st.write("**Class distribution**")
    st.bar_chart(filtered["sentiment"].value_counts().reindex(LABELS))

    st.write("**Most recent comments**")
    st.dataframe(
        filtered.sort_values("created_at_dt", ascending=False)
        [["created_at", "product_topic", "source", "sentiment", "text"]].head(20),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# 3. Live fetch of new comments
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Fetch new comments and score them immediately")
    st.caption("Comments are pulled from the public Hacker News Algolia API at request time.")
    fetch_left, fetch_right = st.columns([2, 1])
    query = fetch_left.text_input("Topic to fetch", value="iPhone")
    max_items = fetch_right.slider("Number of comments", 10, 100, 30, step = 10)

    if st.button("Fetch and score"):
        try:
            response = requests.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={"query": query, "tags": "comment", "hitsPerPage": max_items},
                timeout=20,
            )
            hits = response.json().get("hits", [])
            texts = [core.clean_html_tags(hit.get("comment_text") or "") for hit in hits]
            texts = [text for text in texts if len(text.split()) >= 5]
            if not texts:
                st.warning("No comments returned for this query.")
            else:
                probabilities, _ = predict_with_probabilities(texts)
                labels = [LABELS[int(np.argmax(row))] for row in probabilities]
                result = pd.DataFrame({
                    "comment": [text[:280] for text in texts],
                    "predicted_sentiment": labels,
                    "confidence": [f"{row.max() * 100:.1f}%" for row in probabilities],
                })
                st.dataframe(result, use_container_width=True)
                st.bar_chart(pd.Series(labels).value_counts().reindex(LABELS).fillna(0))
        except Exception as error:
            st.error(f"The live fetch failed: {error}")

# ---------------------------------------------------------------------------
# 4. Batch CSV analysis
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Score a CSV file of comments")
    st.caption("Upload a CSV with a text column; the app returns every comment with its "
               "predicted label, the calibrated probabilities and the top contributing words.")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        text_column = st.selectbox(
            "Column that holds the text",
            [column for column in frame.columns
             if frame[column].dtype == object] or list(frame.columns),
        )
        if st.button("Run batch analysis"):
            texts = frame[text_column].astype(str).tolist()
            probabilities, matrix = predict_with_probabilities(texts)
            output = frame.copy()
            output["predicted_sentiment"] = [LABELS[int(np.argmax(row))] for row in probabilities]
            for class_index, label in enumerate(LABELS):
                output[f"probability_{label.lower()}"] = probabilities[:, class_index].round(3)
            output["top_words"] = [
                ", ".join(word for word, _ in top_contributors(
                    matrix[index:index + 1], int(np.argmax(probabilities[index])), k=5))
                for index in range(len(texts))
            ]
            st.dataframe(output.head(50), use_container_width=True)
            st.bar_chart(output["predicted_sentiment"].value_counts().reindex(LABELS).fillna(0))

            buffer = io.StringIO()
            output.to_csv(buffer, index=False)
            st.download_button("Download results", buffer.getvalue(),
                               file_name="techpulse_batch_results.csv", mime="text/csv")

st.divider()
st.caption(
    "Model: TF-IDF (word and character n-grams) with handcrafted style features, "
    "calibrated linear classifier, compared against a majority baseline, logistic "
    "regression, multinomial naive Bayes and sentence embeddings."
)
