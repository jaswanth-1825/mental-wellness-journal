import datetime as dt

import pandas as pd
import streamlit as st
from transformers import pipeline

from tips import TIPS, CRISIS_NOTE

st.set_page_config(page_title="Student Mental Wellness Journal", page_icon="🧠")


@st.cache_resource(show_spinner="Loading emotion model (first run only)...")
def load_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )


classifier = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("🧠 Student Mental Wellness Journal Analyzer")
st.caption("Write how you feel. The app detects your emotion and tracks your mood over time. "
           "This is a self-reflection tool, not a medical or diagnostic tool.")

entry = st.text_area("How was your day?", height=150,
                     placeholder="e.g. I feel stressed about my exams...")

if st.button("Analyze", type="primary"):
    if not entry.strip():
        st.warning("Please write something first.")
    else:
        scores = sorted(classifier(entry[:2000])[0], key=lambda s: s["score"], reverse=True)
        top = scores[0]
        st.session_state.history.append({
            "time": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "entry": entry,
            "emotion": top["label"],
            "confidence": round(top["score"], 3),
        })

        st.subheader(f"Detected emotion: {top['label'].capitalize()} ({top['score']:.0%})")
        st.bar_chart(pd.DataFrame(scores).set_index("label")["score"])
        st.info(TIPS.get(top["label"], "Take a moment to breathe and be kind to yourself."))
        if top["label"] in ("sadness", "fear", "anger"):
            st.caption(CRISIS_NOTE)

if st.session_state.history:
    st.divider()
    st.subheader("Your mood history")
    df = pd.DataFrame(st.session_state.history)
    counts = df["emotion"].value_counts()
    st.bar_chart(counts)
    st.dataframe(df[["time", "emotion", "confidence", "entry"]], width="stretch")
    st.download_button("Download history (CSV)", df.to_csv(index=False),
                       "mood_history.csv", "text/csv")
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()
