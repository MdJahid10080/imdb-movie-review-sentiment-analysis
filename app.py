import re
from pathlib import Path
import pickle

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

st.set_page_config(
    page_title="CineSense | Movie Review Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def clean_text(text):
    """Apply the exact preprocessing used before TF-IDF transformation."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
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


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(124, 58, 237, .20), transparent 34%),
          radial-gradient(ellipse at 90% 12%, rgba(14, 165, 233, .12), transparent 30%),
          #0b1020;
        color: #f4f5fb;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(11,16,32,.75); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a31 0%, #0d1426 100%);
        border-right: 1px solid rgba(148,163,184,.13);
    }
    .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
    .hero {
        padding: 2.1rem 2.3rem;
        border: 1px solid rgba(167,139,250,.28);
        border-radius: 25px;
        background: linear-gradient(120deg, rgba(91,33,182,.34), rgba(30,64,175,.18) 58%, rgba(15,23,42,.72));
        box-shadow: 0 20px 65px rgba(0,0,0,.22);
        margin-bottom: 1.6rem;
    }
    .eyebrow {
        color: #c4b5fd; text-transform: uppercase; letter-spacing: .18em;
        font-size: .72rem; font-weight: 700; margin-bottom: .7rem;
    }
    .hero-title { font-family: 'Space Grotesk', sans-serif; font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.08; font-weight: 700; color: #fff; margin: 0 0 .8rem 0; }
    .hero-copy { color: #cbd5e1; font-size: 1.02rem; max-width: 720px; line-height: 1.65; }
    .pill {
        display: inline-block; padding: .38rem .72rem; margin: .8rem .35rem 0 0;
        border-radius: 999px; border: 1px solid rgba(196,181,253,.3);
        background: rgba(139,92,246,.13); color: #ddd6fe; font-size: .75rem; font-weight: 600;
    }
    .panel {
        background: rgba(18,27,48,.82); border: 1px solid rgba(148,163,184,.16);
        border-radius: 20px; padding: 1.25rem 1.35rem; min-height: 100%;
    }
    .panel-kicker { color: #a5b4fc; font-size: .72rem; text-transform: uppercase;
        letter-spacing: .13em; font-weight: 700; margin-bottom: .45rem; }
    .panel-title { color: #f8fafc; font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem; font-weight: 600; margin-bottom: .45rem; }
    .muted { color: #aab6ca; line-height: 1.6; font-size: .91rem; }
    .result {
        border-radius: 20px; padding: 1.3rem 1.45rem; margin-top: 1rem;
        border: 1px solid; background: rgba(15,23,42,.8);
    }
    .positive { border-color: rgba(52,211,153,.45); background: linear-gradient(120deg, rgba(6,78,59,.48), rgba(15,23,42,.86)); }
    .negative { border-color: rgba(251,113,133,.45); background: linear-gradient(120deg, rgba(136,19,55,.42), rgba(15,23,42,.86)); }
    .result-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .14em;
        font-weight: 700; color: #cbd5e1; }
    .result-value { font-family: 'Space Grotesk', sans-serif; font-size: 2rem;
        font-weight: 700; margin: .25rem 0; color: white; }
    div.stButton > button[kind="primary"] {
        border: 0; border-radius: 12px; min-height: 3rem; font-weight: 700;
        background: linear-gradient(90deg, #7c3aed, #4f46e5);
        box-shadow: 0 8px 22px rgba(99,102,241,.25);
    }
    div.stButton > button[kind="primary"]:hover { filter: brightness(1.12); border: 0; }
    .stTextArea textarea, .stSelectbox [data-baseweb="select"] {
        background: #111b30 !important; color: #f8fafc !important;
        border-color: rgba(148,163,184,.25) !important; border-radius: 13px !important;
    }
    label, [data-testid="stMarkdownContainer"] p { color: #dbe3f2; }
    .step {
        display: flex; gap: .8rem; align-items: flex-start; margin: .9rem 0;
        color: #cbd5e1; line-height: 1.5;
    }
    .step-num { flex: 0 0 1.8rem; height: 1.8rem; border-radius: 9px;
        display: grid; place-items: center; background: rgba(139,92,246,.2);
        color: #ddd6fe; font-weight: 700; }
    .footer { text-align: center; color: #8290a8; font-size: .78rem; padding-top: 2rem; }
    hr { border-color: rgba(148,163,184,.15); }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown("""
<div class="hero">
  <div class="eyebrow">✦ Natural Language Processing · Interactive AI Demo</div>
  <div class="hero-title">Every review tells a story.<br>Discover its sentiment.</div>
  <div class="hero-copy">
    Meet <b>CineSense</b> — an IMDB movie review analyzer that uses machine learning
    to understand whether a review feels positive or negative.
  </div>
  <span class="pill">🎬 IMDB Reviews</span>
  <span class="pill">✦ TF-IDF</span>
  <span class="pill">⚡ Logistic Regression</span>
</div>
""", unsafe_allow_html=True)

try:
    model, vectorizer = load_artifacts()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

with st.sidebar:
    st.markdown("## 🎞️ CineSense")
    st.caption("Your little movie-review lab")
    st.markdown("---")
    st.markdown("### How it works")
    for number, title in [
        ("1", "Paste a movie review"),
        ("2", "Text is cleaned and prepared"),
        ("3", "TF-IDF converts words into features"),
        ("4", "The model predicts sentiment"),
    ]:
        st.markdown(
            f'<div class="step"><span class="step-num">{number}</span><span>{title}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.markdown("### Model toolkit")
    st.markdown("- **Vectorization:** TF-IDF\n- **Classifier:** Logistic Regression\n- **Task:** Binary sentiment analysis")
    st.caption("Built as an educational NLP project.")

left, right = st.columns([1.65, 1], gap="large")

with left:
    st.markdown('<div class="panel-kicker">01 / Your review</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">What did you think of the movie?</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Paste a review below. The analyzer will look for the overall positive or negative tone.</p>', unsafe_allow_html=True)

    examples = {
        "Choose a sample review…": "",
        "Positive · Great performances": "An outstanding film with brilliant performances, a gripping story and beautiful cinematography. I enjoyed every minute.",
        "Negative · Disappointing story": "A boring and disappointing movie with weak acting, a predictable plot and terrible dialogue. I could not wait for it to end.",
        "Mixed · Interesting but flawed": "The movie had some excellent scenes and a talented cast, but the story was slow and the ending was disappointing.",
    }
    sample_choice = st.selectbox("Need inspiration? Try a sample", list(examples.keys()))
    if st.button("Use selected sample", use_container_width=True):
        if examples[sample_choice]:
            st.session_state["review_input"] = examples[sample_choice]
        else:
            st.info("Choose one of the sample reviews first.")

    review = st.text_area(
        "Movie review",
        key="review_input",
        height=210,
        placeholder="Example: The story was engaging, the characters felt real, and the performances were excellent...",
        label_visibility="collapsed",
    )
    st.caption(f"{len(review.split())} words · Your text is processed for prediction and is not displayed publicly.")
    analyze = st.button("✨  Analyze my review", type="primary", use_container_width=True)

with right:
    st.markdown('<div class="panel-kicker">02 / The experience</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">A little insight, powered by NLP.</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Your review is transformed into numerical text features, then passed to the trained classifier.</p>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**What you will get**")
    st.markdown("😊  Positive or negative prediction")
    st.markdown("📊  Model confidence score (when available)")
    st.markdown("🧠  A quick look at how text classification works")
    st.markdown("---")
    st.markdown('<p class="muted">Tip: Full sentences with clear opinions usually give the model more useful information than a single word.</p>', unsafe_allow_html=True)

if analyze:
    if not review.strip():
        st.warning("Add a movie review before analyzing.")
    else:
        cleaned_review = clean_text(review)
        if not cleaned_review:
            st.warning("Please enter a review containing readable words.")
        else:
            try:
                features = vectorizer.transform([cleaned_review])
                prediction = int(model.predict(features)[0])
                is_positive = prediction == 1
                sentiment = "POSITIVE" if is_positive else "NEGATIVE"
                emoji = "😊" if is_positive else "😞"
                style = "positive" if is_positive else "negative"
                st.markdown("---")
                st.markdown('<div class="panel-kicker">03 / Your result</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="result {style}"><div class="result-label">Predicted sentiment</div>'
                    f'<div class="result-value">{emoji} {sentiment}</div>'
                    f'<div class="muted">The model detected an overall {sentiment.lower()} tone in this review.</div></div>',
                    unsafe_allow_html=True,
                )

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features)[0]
                    class_probabilities = dict(zip(model.classes_, probabilities))
                    confidence = float(class_probabilities.get(prediction, 0.0))
                    st.markdown("#### Prediction confidence")
                    st.progress(max(0.0, min(confidence, 1.0)))
                    metric_col, note_col = st.columns([1, 2])
                    metric_col.metric("Model confidence", f"{confidence:.1%}")
                    note_col.markdown(
                        '<p class="muted">This score reflects the model probability for its selected class. '
                        'It is not a guarantee that the interpretation is correct.</p>',
                        unsafe_allow_html=True,
                    )
                st.caption("Prediction generated by your trained TF-IDF + Logistic Regression model.")
            except Exception as error:
                st.error(f"Prediction failed: {error}")

st.markdown("""
<div class="footer">
  CINESENSE · IMDB MOVIE REVIEW SENTIMENT ANALYSIS<br>
  A machine-learning learning project · Predictions are estimates, not guarantees.
</div>
""", unsafe_allow_html=True)
