import re
from pathlib import Path
import pickle

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"


def clean_text(text):
    """Apply the exact preprocessing used before TF-IDF transformation."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"n't\\b", " not", text)
    text = re.sub(r"\\bcan't\\b", "can not", text)
    text = re.sub(r"\\bwon't\\b", "will not", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        missing = [
            name for name, path in [
                ("model.pkl", MODEL_PATH),
                ("tfidf_vectorizer.pkl", VECTORIZER_PATH),
            ] if not path.exists()
        ]
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
            + ". Upload both pickle files to the repository root."
        )

    # Only load pickle files that belong to this trusted project repository.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    with VECTORIZER_PATH.open("rb") as file:
        vectorizer = pickle.load(file)
    return model, vectorizer


st.set_page_config(
    page_title="IMDB Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

st.title("🎬 IMDB Movie Review Sentiment Analyzer")
st.write(
    "Enter a movie review below and the trained NLP model will classify "
    "its sentiment as **Positive** or **Negative**."
)

with st.expander("About this project"):
    st.write(
        "This application uses a TF-IDF vectorizer and a trained Logistic "
        "Regression classifier built from labeled IMDB movie reviews. "
        "The same text-cleaning steps used during model training are applied "
        "before prediction."
    )

try:
    model, vectorizer = load_artifacts()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

review = st.text_area(
    "Write or paste your movie review",
    placeholder="Example: The story was engaging and the performances were excellent...",
    height=180,
)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a movie review first.")
    else:
        cleaned_review = clean_text(review)
        if not cleaned_review:
            st.warning("Please enter a review containing some readable words.")
        else:
            features = vectorizer.transform([cleaned_review])
            prediction = int(model.predict(features)[0])

            if prediction == 1:
                st.success("Predicted sentiment: POSITIVE 😊")
            else:
                st.error("Predicted sentiment: NEGATIVE 😞")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(features)[0]
                class_probabilities = dict(zip(model.classes_, probabilities))
                confidence = float(class_probabilities.get(prediction, 0.0))
                st.metric("Model confidence", f"{confidence:.1%}")

st.caption(
    "Educational demonstration. Predictions may be incorrect, especially "
    "for sarcasm, mixed opinions, or reviews outside the IMDB domain."
)
