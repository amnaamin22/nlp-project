"""Streamlit app for four-class AI movie framing classification."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
CLASS_INFO = {
    "benefit": ("🟢", "AI is presented mainly as helpful or beneficial."),
    "threat": ("🔴", "AI is presented mainly as dangerous or harmful."),
    "mixed": ("🟡", "AI is presented with both positive and negative effects."),
    "neutral": ("⚪", "AI is present but is not clearly framed as good or bad."),
}


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(BASE_DIR / "models" / "vectorizer.joblib")
    classifier = joblib.load(BASE_DIR / "models" / "classifier.joblib")
    return vectorizer, classifier


st.set_page_config(
    page_title="AI Movie Framing Classifier",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 How does this movie frame AI?")
st.write(
    "Enter a movie plot summary to classify its portrayal of Artificial Intelligence "
    "as **benefit**, **threat**, **mixed**, or **neutral**."
)

vectorizer, classifier = load_artifacts()

examples = {
    "Choose an example (optional)": "",
    "Rogue robots": (
        "A rogue robot army turns against humanity and tries to destroy the world."
    ),
    "Friendly android": (
        "A friendly android helps a lonely boy and saves his family from danger."
    ),
    "Mixed effects": (
        "A scientist creates an android who becomes more human than her creator "
        "expected, raising questions about trust and control."
    ),
}
choice = st.selectbox("Try an example", list(examples))
plot_text = st.text_area(
    "Movie plot / overview",
    value=examples[choice],
    height=180,
    placeholder="Paste an English movie plot summary here...",
)

if st.button("Predict framing", type="primary", use_container_width=True):
    cleaned = clean_text(plot_text)
    if len(plot_text.split()) < 5 or not cleaned.strip():
        st.warning("Please enter a plot summary containing at least five words.")
    else:
        features = vectorizer.transform([cleaned])
        probabilities = classifier.predict_proba(features)[0]
        classes = classifier.classes_
        best_index = int(np.argmax(probabilities))
        predicted_class = str(classes[best_index])
        icon, description = CLASS_INFO[predicted_class]

        st.subheader(f"{icon} Predicted class: {predicted_class.upper()}")
        st.write(description)
        st.metric("Highest class probability", f"{probabilities[best_index]:.1%}")
        st.caption(
            "These are model-estimated probabilities, not guaranteed certainty. "
            "The dataset labels are subjective."
        )

        probability_table = (
            pd.DataFrame({"Class": classes, "Probability": probabilities})
            .sort_values("Probability", ascending=False)
            .set_index("Class")
        )
        st.bar_chart(probability_table)
        st.dataframe(
            probability_table.style.format({"Probability": "{:.1%}"}),
            use_container_width=True,
        )

        if probabilities[best_index] < 0.45:
            st.info(
                "The model is not strongly confident. This may be an ambiguous plot "
                "or a case that differs from the training examples."
            )
        with st.expander("View the preprocessed text"):
            st.write(cleaned)

with st.expander("About the model and dataset"):
    st.markdown(
        "- **Dataset:** All AI Movies, core subset (2,015 raw records).\n"
        "- **Input:** `overview`; **target:** `frame`.\n"
        "- **Classes:** benefit, threat, mixed, neutral.\n"
        "- **Preprocessing:** lowercase, alphabetic tokenization, stop-word removal "
        "(negations retained), and Porter stemming.\n"
        "- **Text representation:** TF-IDF with unigrams, bigrams and trigrams.\n"
        "- **Selected model:** balanced Logistic Regression. Four models were compared "
        "using a stratified 80/20 train/test split.\n"
        "- **Test accuracy:** 47.63%; **weighted F1:** 0.4736; **macro F1:** 0.4378.\n"
        "- **Limitation:** The classes overlap and the source labels are AI-generated "
        "rather than independently verified human annotations."
    )
