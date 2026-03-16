"""
app.py — Streamlit UI for the Disaster Tweet Classifier

Run:  streamlit run app.py
"""
"code for data science competition"
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import clean_text, load_and_clean


# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disaster Tweet Classifier",
    page_icon="🚨",
    layout="wide",
)


# ─── Load model (cached — only runs once) ─────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        pipeline = joblib.load("model.pkl")
        return pipeline
    except FileNotFoundError:
        return None


pipeline = load_model()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚨 Disaster Tweets")
    st.markdown("---")

    model_status = "✅ Model loaded" if pipeline else "❌ No model found — run `python train.py` first"
    st.markdown(f"**Model status:** {model_status}")
    st.markdown("---")

    st.markdown("**How to use:**")
    st.markdown(
        """
1. Run `python train.py` once to build the model
2. Use **Predict** tab to classify a tweet live
3. Use **Clean Dataset** tab to process your CSV
4. Use **Batch Predict** tab to classify test.csv
"""
    )
    st.markdown("---")
    st.caption("Built with scikit-learn + Streamlit")


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_predict, tab_clean, tab_batch = st.tabs(
    ["🔍 Predict a tweet", "🧹 Clean dataset", "📊 Batch predict"]
)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Live single-tweet prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.header("Classify a single tweet")
    st.markdown("Type or paste any tweet below and get an instant prediction.")

    tweet_input = st.text_area(
        "Tweet text",
        placeholder="e.g. Forest fire near La Ronge Sask. Canada",
        height=100,
    )

    if st.button("Classify", type="primary", disabled=pipeline is None):
        if not tweet_input.strip():
            st.warning("Please enter a tweet first.")
        else:
            cleaned = clean_text(tweet_input)
            pred = pipeline.predict([cleaned])[0]
            proba = pipeline.predict_proba([cleaned])[0]
            confidence = proba[pred]

            col1, col2, col3 = st.columns(3)

            with col1:
                label = "🚨 Real Disaster" if pred == 1 else "✅ Not a Disaster"
                st.metric("Prediction", label)

            with col2:
                st.metric("Confidence", f"{confidence:.1%}")

            with col3:
                st.metric(
                    "Disaster probability",
                    f"{proba[1]:.1%}",
                )

            with st.expander("See cleaned text"):
                st.code(cleaned)

            # Confidence bar
            st.markdown("**Confidence breakdown**")
            prob_df = pd.DataFrame(
                {"Label": ["Not a Disaster", "Real Disaster"], "Probability": proba}
            )
            st.bar_chart(prob_df.set_index("Label"))


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Upload and clean a raw CSV
# ══════════════════════════════════════════════════════════════════════════════
with tab_clean:
    st.header("Clean your dataset")
    st.markdown(
        "Upload `train.csv` or `test.csv` to preview the cleaning steps "
        "and download a cleaned version ready for training."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file:
        raw_df = pd.read_csv(uploaded_file)
        st.subheader("Raw data preview")
        st.dataframe(raw_df.head(20), use_container_width=True)

        with st.spinner("Cleaning …"):
            # Write to a temp location so load_and_clean can process it
            raw_df.to_csv("/tmp/_uploaded.csv", index=False)
            clean_df = load_and_clean("/tmp/_uploaded.csv")

        st.subheader("Cleaned data preview")
        show_cols = [c for c in ["text", "cleaned_text", "text_length", "has_keyword", "keyword", "target"] if c in clean_df.columns]
        st.dataframe(clean_df[show_cols].head(20), use_container_width=True)

        # Stats
        st.subheader("Dataset stats")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total rows", len(clean_df))
        col2.metric("Empty after cleaning", int((clean_df["cleaned_text"] == "").sum()))
        col3.metric("Avg tweet length", f"{clean_df['text_length'].mean():.0f} chars")
        if "target" in clean_df.columns:
            col4.metric("Disaster tweets", int(clean_df["target"].sum()))

        if "target" in clean_df.columns:
            st.subheader("Class distribution")
            dist = clean_df["target"].value_counts().rename({0: "Not disaster", 1: "Disaster"})
            st.bar_chart(dist)

        # Download button
        csv_bytes = clean_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download cleaned CSV",
            data=csv_bytes,
            file_name="cleaned_tweets.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Batch prediction on test.csv
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.header("Batch predict on a CSV")
    st.markdown(
        "Upload `test.csv` (or any tweet CSV). The model will classify every row."
    )

    if pipeline is None:
        st.error("No model found. Please run `python train.py` first.")
    else:
        batch_file = st.file_uploader("Upload CSV for batch prediction", type="csv", key="batch")

        if batch_file:
            batch_df = pd.read_csv(batch_file)
            batch_df["keyword"] = batch_df.get("keyword", pd.Series("")).fillna("")
            batch_df["location"] = batch_df.get("location", pd.Series("")).fillna("")
            batch_df["cleaned_text"] = batch_df["text"].apply(clean_text)

            with st.spinner("Running predictions …"):
                preds = pipeline.predict(batch_df["cleaned_text"])
                probas = pipeline.predict_proba(batch_df["cleaned_text"])

            batch_df["prediction"] = preds
            batch_df["confidence"] = np.max(probas, axis=1).round(4)
            batch_df["disaster_prob"] = probas[:, 1].round(4)
            batch_df["label"] = batch_df["prediction"].map({1: "Disaster", 0: "Not Disaster"})

            st.subheader("Results preview")
            display_cols = ["text", "label", "confidence", "disaster_prob"]
            if "target" in batch_df.columns:
                display_cols.insert(2, "target")
            st.dataframe(batch_df[display_cols].head(30), use_container_width=True)

            # Summary
            st.subheader("Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total tweets", len(batch_df))
            c2.metric("Predicted disasters", int(preds.sum()))
            c3.metric("Avg confidence", f"{batch_df['confidence'].mean():.1%}")

            # Download predictions
            out_csv = batch_df[["id", "text", "label", "prediction", "confidence", "disaster_prob"]].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download predictions CSV",
                data=out_csv,
                file_name="predictions.csv",
                mime="text/csv",
            )