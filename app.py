import re
from pathlib import Path
import pickle

import streamlit as st
from text_analysis import detect_abusive_language, rule_based_sentiment

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

st.set_page_config(
    page_title="CineSense | Movie Review Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def clean_text(text):
    """Apply the same normalization used during model training."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    # Expand special contractions before the general n't rule.
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bain't\b", "is not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    missing = [
        name for name, path in [
            ("model.pkl", MODEL_PATH),
            ("tfidf_vectorizer.pkl", VECTORIZER_PATH),
        ] if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
            + ". Upload both pickle files to the repository root."
        )
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    with VECTORIZER_PATH.open("rb") as file:
        vectorizer = pickle.load(file)
    return model, vectorizer


# ----------------------------- Theme ---------------------------------
with st.sidebar:
    st.markdown("## 🎬 CineSense")
    st.caption("Your personal movie-review studio")
    theme = st.radio("Choose your atmosphere", ["Midnight", "Cinema light"], horizontal=True)
    st.markdown("---")
    st.markdown("### The process")
    st.markdown(
        "① **Write** a movie review\n\n"
        "② **Transform** text with TF-IDF\n\n"
        "③ **Predict** sentiment with Logistic Regression"
    )
    st.markdown("---")
    st.markdown("**Powered by**")
    st.caption("Python · Streamlit · NLP · Scikit-learn")
    st.markdown("[View project on GitHub](https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis)")

if theme == "Midnight":
    # Noir Cinema: deep charcoal, cinematic teal highlights and warm spotlight accents.
    page_bg = "#080d12"
    panel_bg = "rgba(16, 27, 33, .94)"
    text_main = "#f3f8f6"
    text_muted = "#a6b8b5"
    border = "rgba(99, 230, 190, .19)"
    hero = "linear-gradient(118deg, #123b3a 0%, #142d35 48%, #171d27 100%)"
    accent = "#63e6be"
    input_bg = "#0c171d"
else:
    page_bg = "#f3f5fb"
    panel_bg = "rgba(255, 255, 255, .94)"
    text_main = "#18223a"
    text_muted = "#596780"
    border = "rgba(71, 85, 105, .18)"
    hero = "linear-gradient(120deg, #e9ddff 0%, #dceaff 58%, #ffffff 100%)"
    accent = "#5b35b5"
    input_bg = "#ffffff"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp {{
    background: radial-gradient(ellipse at 7% 0%, rgba(45,212,191,.13), transparent 34%),
                radial-gradient(ellipse at 96% 10%, rgba(245,158,11,.07), transparent 27%),
                radial-gradient(ellipse at 50% 100%, rgba(20,184,166,.05), transparent 40%), {page_bg};
    color: {text_main}; font-family: 'DM Sans', sans-serif;
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {panel_bg}; border-right: 1px solid {border}; }}
.block-container {{ max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }}
h1,h2,h3 {{ font-family: 'Space Grotesk', sans-serif !important; color: {text_main} !important; }}
p, label, [data-testid="stMarkdownContainer"] {{ color: {text_main}; }}
.hero {{
  padding: 2.4rem 2.5rem; border-radius: 27px; border: 1px solid {border};
  background: {hero}; box-shadow: 0 24px 70px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.05); margin-bottom: 1.35rem;
  position: relative; overflow: hidden;
}}
.eyebrow {{ color: {accent}; font-weight: 700; font-size: .72rem; letter-spacing: .19em; text-transform: uppercase; }}
.hero-title {{ font-family: 'Space Grotesk',sans-serif; font-size: clamp(2.1rem,4.3vw,3.7rem);
  line-height: 1.04; font-weight: 700; color: {text_main}; margin: .75rem 0; }}
.hero-copy {{ color: {text_muted}; font-size: 1.02rem; max-width: 720px; line-height: 1.65; }}
.tag {{ display:inline-block; margin: .85rem .35rem 0 0; padding:.4rem .8rem; border-radius:99px;
  border:1px solid {border}; color:{text_main}; background:{panel_bg}; font-size:.76rem; font-weight:600; }}
.panel {{ background:{panel_bg}; border:1px solid {border}; border-radius:20px; padding:1.2rem 1.35rem; }}
.kicker {{ color:{accent}; font-size:.72rem; font-weight:700; letter-spacing:.15em; text-transform:uppercase; }}
.muted {{ color:{text_muted}; line-height:1.65; }}
.result {{ border-radius:20px; padding:1.4rem 1.5rem; border:1px solid; margin:.8rem 0; }}
.positive {{ background:linear-gradient(115deg,rgba(16,185,129,.17),{panel_bg}); border-color:rgba(16,185,129,.55); }}
.negative {{ background:linear-gradient(115deg,rgba(244,63,94,.16),{panel_bg}); border-color:rgba(244,63,94,.55); }}
.result-title {{ font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; color:{text_main}; }}
div.stButton > button[kind="primary"] {{
  border:0; border-radius:13px; min-height:3.05rem; font-weight:700;
  background:linear-gradient(100deg,#0f9f86,#087e83); color:#f5fffc;
  box-shadow:0 9px 26px rgba(20,184,166,.20);
}}
div.stButton > button {{ border-radius:11px; }}
.stTextArea textarea {{ background:{input_bg} !important; color:{text_main} !important;
  border:1px solid {border} !important; border-radius:14px !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.5rem; }}
.stTabs [data-baseweb="tab"] {{ border-radius:11px 11px 0 0; padding:.7rem 1rem; }}
div[data-testid="stMetric"] {{ background:{panel_bg}; border:1px solid {border}; padding:1rem; border-radius:15px; }}
.footer {{ text-align:center; color:{text_muted}; font-size:.78rem; padding-top:2rem; }}
.nav-caption {{
  color: {text_muted};
  font-size: .76rem;
  text-align: center;
  margin-top: -.25rem;
  opacity: .88;
}}
.stApp div[data-testid="stVerticalBlockBorderWrapper"]:has(button[key="nav_studio"]),
.stApp div[data-testid="stVerticalBlockBorderWrapper"]:has(button[key="nav_samples"]),
.stApp div[data-testid="stVerticalBlockBorderWrapper"]:has(button[key="nav_model"]) {{
  border-color: {border};
  border-radius: 18px;
}}
.stApp div[data-testid="stButton"] button[kind="primary"] {{
  border: 1px solid {accent};
  box-shadow: 0 6px 18px rgba(20,184,166,.16);
}}
.stApp div[data-testid="stButton"] button[kind="secondary"] {{
  background: transparent;
  border: 1px solid transparent;
  color: {text_muted};
}}
.stApp div[data-testid="stButton"] button[kind="secondary"]:hover {{
  background: {panel_bg};
  border-color: {border};
  color: {text_main};
}}
hr {{ border-color:{border}; }}

/* Midnight Noir Cinema navigation and surface treatment */
/* Home-page navigation presented inside a single bordered container */
.stApp div[data-testid="stRadio"] {{
  margin: 0;
  padding: .15rem .1rem;
  border-bottom: 0;
}}
.stApp div[data-testid="stRadio"] > label {{
  display: none;
}}
.stApp div[data-testid="stRadio"] [role="radiogroup"] {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .55rem;
  background: transparent;
}}
.stApp div[data-testid="stRadio"] [role="radio"] {{
  min-height: 2.7rem;
  padding: .55rem 1.15rem;
  border: 1px solid transparent;
  border-radius: 999px;
  background: transparent;
  color: {text_muted};
  transition: all .18s ease;
}}
.stApp div[data-testid="stRadio"] [role="radio"]:hover {{
  color: {text_main};
  border-color: {border};
  background: {panel_bg};
}}
.stApp div[data-testid="stRadio"] [role="radio"][aria-checked="true"] {{
  color: {text_main};
  border-color: {accent};
  background: {panel_bg};
  box-shadow: 0 5px 18px rgba(0,0,0,.12);
  font-weight: 700;
}}
.stApp div[data-testid="stRadio"] [role="radio"] > div:first-child {{
  display: none;
}}
.stApp div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-color: {border};
  border-radius: 18px;
}}
.stApp .stTextArea textarea:focus {{
  border-color: {accent} !important;
  box-shadow: 0 0 0 1px {accent} !important;
}}

/* Keep Streamlit alert text readable in either selected theme. */
.stApp [data-testid="stAlert"] {{
  background: {panel_bg} !important;
  border: 1px solid {accent} !important;
  color: {text_main} !important;
}}
.stApp [data-testid="stAlert"] *,
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span {{
  color: {text_main} !important;
}}
.stApp [data-testid="stAlert"] svg {{
  color: {accent} !important;
  fill: {accent} !important;
}}
.stApp div.stButton > button:hover {{
  border-color: {accent};
  color: {text_main};
  transform: translateY(-1px);
  transition: all .18s ease;
}}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">✦ Your AI-powered movie review studio</div>
  <div class="hero-title">Feel the movie.<br>Decode the review.</div>
  <div class="hero-copy">Discover the emotion behind every review. Write your thoughts, run the analyzer,
  and explore how a machine-learning model reads movie sentiment.</div>
  <span class="tag">🎞️ IMDB Reviews</span>
  <span class="tag">✦ TF-IDF</span>
  <span class="tag">⚡ Logistic Regression</span>
</div>
""", unsafe_allow_html=True)

try:
    model, vectorizer = load_artifacts()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

SAMPLES = {
    "A feel-good masterpiece": "An outstanding film with brilliant performances, a gripping story and beautiful cinematography. I enjoyed every minute.",
    "A disappointing watch": "A boring and disappointing movie with weak acting, a predictable plot and terrible dialogue. I could not wait for it to end.",
    "A mixed experience": "The movie had some excellent scenes and a talented cast, but the story was slow and the ending was disappointing.",
}

if "review_text" not in st.session_state:
    st.session_state.review_text = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


def clear_review():
    st.session_state.review_text = ""
    st.session_state.last_result = None


def load_sample(sample):
    st.session_state.review_text = sample
    st.session_state.selected_sample = sample
    st.session_state.last_result = None
    st.session_state.active_tab = "Sentiment studio"


if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Sentiment studio"

with st.container(border=True):
    nav_cols = st.columns(3, gap="small")
    nav_items = [
        ("Sentiment studio", "🎬", "Analyze a review", "nav_studio"),
        ("Try sample reviews", "🍿", "Explore examples", "nav_samples"),
        ("Behind the model", "🧠", "How the AI works", "nav_model"),
    ]
    for col, (section, icon, caption, key) in zip(nav_cols, nav_items):
        with col:
            is_active = st.session_state.active_tab == section
            if st.button(
                f"{icon}  {section}",
                key=key,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = section
                st.rerun()
            st.markdown(
                f'<div class="nav-caption">{caption}</div>',
                unsafe_allow_html=True,
            )

active_tab = st.session_state.active_tab

if active_tab == "Sentiment studio":
    intro, info = st.columns([1.55, 1], gap="large")
    with intro:
        st.markdown('<div class="kicker">01 / Write your review</div>', unsafe_allow_html=True)
        st.subheader("What's your take on the movie?")
        st.markdown('<p class="muted">Share a few honest sentences. The model will estimate the overall sentiment.</p>', unsafe_allow_html=True)
        with st.form("sentiment_form", clear_on_submit=False):
            review = st.text_area(
                "Your movie review",
                key="review_text",
                height=205,
                placeholder="The story pulled me in from the first scene...",
                label_visibility="collapsed",
            )
            word_count = len(review.split())
            submitted = st.form_submit_button("✨  Analyze sentiment", type="primary", use_container_width=True)
        clear_col, tip_col = st.columns([1, 3])
        with clear_col:
            st.button("Clear review", on_click=clear_review, use_container_width=True)
        with tip_col:
            st.caption(f"{word_count} words · Tip: detailed opinions give the model more context.")
        if submitted:
            cleaned = clean_text(review)
            if not review.strip() or not cleaned:
                st.warning("Please enter a movie review with readable words.")
            else:
                try:
                    features = vectorizer.transform([cleaned])
                    prediction = int(model.predict(features)[0])
                    model_sentiment = "Positive" if prediction == 1 else "Negative"
                    sentiment = model_sentiment
                    decision_source = "Logistic Regression"
                    confidence = None
                    probabilities = None
                    if hasattr(model, "predict_proba"):
                        raw = model.predict_proba(features)[0]
                        probabilities = {str(label): float(prob) for label, prob in zip(model.classes_, raw)}
                        confidence = float(probabilities.get(str(prediction), 0.0))

                    # Correct clear short expressions when the classifier misses their polarity.
                    rule_sentiment = rule_based_sentiment(review)
                    if rule_sentiment is not None and rule_sentiment != model_sentiment:
                        sentiment = rule_sentiment
                        decision_source = "Rule-assisted correction"
                        confidence = None

                    abusive_terms = detect_abusive_language(review)
                    result = {
                        "sentiment": sentiment,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "review": review,
                        "decision_source": decision_source,
                        "abusive_terms": abusive_terms,
                    }
                    st.session_state.last_result = result
                    st.session_state.analysis_history.insert(0, result)
                    st.session_state.analysis_history = st.session_state.analysis_history[:5]
                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    with info:
        with st.container(border=True):
            st.markdown('<div class="kicker">02 / Your AI insight</div>', unsafe_allow_html=True)
            st.subheader("A quick read on the mood")
            st.markdown('<p class="muted">Your words are cleaned, transformed into TF-IDF features, and passed to the trained classifier.</p>', unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("**You will see**")
            st.markdown("😊  Positive or negative sentiment")
            st.markdown("📊  Confidence estimate, when available")
            st.markdown("🔎  Class probability breakdown")
            st.markdown("---")
            st.markdown('<p class="muted">The result is a model estimate, not a human review or a guarantee of meaning.</p>', unsafe_allow_html=True)

    result = st.session_state.last_result
    if result:
        st.markdown("---")
        st.markdown('<div class="kicker">03 / Analysis result</div>', unsafe_allow_html=True)
        is_positive = result["sentiment"] == "Positive"
        css_class = "positive" if is_positive else "negative"
        emoji = "😊" if is_positive else "😕"
        st.markdown(
            f'<div class="result {css_class}"><div class="kicker">Predicted sentiment</div>'
            f'<div class="result-title">{emoji} {result["sentiment"]}</div>'
            f'<div class="muted">The model estimates an overall {result["sentiment"].lower()} tone for this review.</div></div>',
            unsafe_allow_html=True,
        )
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Words analyzed", len(result["review"].split()))
        if result["confidence"] is not None:
            metric2.metric("Model confidence", f'{result["confidence"]:.1%}')
        else:
            metric2.metric("Model confidence", "Not available")
        metric3.metric("Decision source", result.get("decision_source", "Logistic Regression"))
        if result["probabilities"] and result.get("decision_source") != "Rule-assisted correction":
            st.markdown("#### Sentiment probability breakdown")
            chart_data = {
                "Sentiment": ["Negative", "Positive"],
                "Probability": [
                    result["probabilities"].get("0", 0.0),
                    result["probabilities"].get("1", 0.0),
                ],
            }
            st.bar_chart(chart_data, x="Sentiment", y="Probability", height=190)
        abusive_terms = result.get("abusive_terms", [])
        if abusive_terms:
            st.markdown(
                f'<div style="background:{panel_bg}; color:{text_main}; border:1px solid {accent}; '
                f'border-left:4px solid {accent}; border-radius:14px; padding:1rem 1.15rem; '
                f'margin:.7rem 0; line-height:1.55;">'
                f'<span style="color:{accent}; font-weight:700;">⚠️ Profanity or insulting language detected:</span> '
                f'<span style="color:{text_main};">{", ".join(abusive_terms)}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:{panel_bg}; color:{text_main}; border:1px solid {border}; '
                f'border-radius:14px; padding:.85rem 1.15rem; margin:.7rem 0;">'
                f'<span style="color:{accent}; font-weight:700;">✓</span> '
                f'<span style="color:{text_main};">No profanity or insulting terms detected.</span></div>',
                unsafe_allow_html=True,
            )
        if result.get("decision_source") == "Rule-assisted correction":
            st.caption("The final sentiment was corrected using a transparent strong-word/negation rule because the classifier disagreed.")
        st.caption("Confidence is the classifier's estimated probability. It is hidden when a rule changes the final sentiment.")

    if st.session_state.analysis_history:
        with st.expander("🕘 Recent analyses in this session"):
            for index, item in enumerate(st.session_state.analysis_history, start=1):
                st.write(f"{index}. **{item['sentiment']}** — {item['review'][:110]}{'…' if len(item['review']) > 110 else ''}")

elif active_tab == "Try sample reviews":
    st.markdown('<div class="kicker">Explore the analyzer</div>', unsafe_allow_html=True)
    st.subheader("Try a review before writing your own")
    st.markdown('<p class="muted">Choose a sample to load it into the sentiment studio. You will see a confirmation here.</p>', unsafe_allow_html=True)
    cards = st.columns(3, gap="medium")
    sample_items = list(SAMPLES.items())
    for index, (title, sample) in enumerate(sample_items):
        with cards[index]:
            with st.container(border=True):
                st.markdown(f"### {['🌟','🍿','🎭'][index]} {title}")
                st.markdown(f'<p class="muted">{sample}</p>', unsafe_allow_html=True)
                st.button("Load into Sentiment Studio", key=f"sample_{index}", on_click=load_sample, args=(sample,), use_container_width=True)

    if st.session_state.get("selected_sample"):
        st.markdown(
            f"""
            <div style="
                margin-top: 1.25rem;
                padding: 1.15rem 1.3rem;
                border-radius: 16px;
                border: 1px solid {accent};
                background: {panel_bg};
                color: {text_main};
            ">
                <div style="font-weight: 700; color: {accent}; margin-bottom: .45rem;">
                    ✓ REVIEW LOADED SUCCESSFULLY
                </div>
                <div style="color: {text_main}; font-weight: 600; margin-bottom: .55rem;">
                    Your sample is ready.
                </div>
                <div style="color: {text_muted}; line-height: 1.6; margin-bottom: .65rem;">
                    Open the <strong style="color: {text_main};">Sentiment studio</strong> tab to analyze it.
                </div>
                <div style="
                    padding: .85rem 1rem;
                    border-radius: 11px;
                    background: {input_bg};
                    border: 1px solid {border};
                    color: {text_main};
                    line-height: 1.6;
                ">{st.session_state.selected_sample}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    st.markdown('<div class="kicker">Inside the machine</div>', unsafe_allow_html=True)
    st.subheader("How CineSense understands a review")
    steps = st.columns(4, gap="medium")
    explanations = [
        ("01", "Text cleaning", "Remove HTML, punctuation and extra spaces; normalize the text."),
        ("02", "TF-IDF", "Convert review words into numerical features the model can process."),
        ("03", "Classification", "Logistic Regression estimates the sentiment class."),
        ("04", "Evaluation", "The notebook evaluates the trained model on held-out test data."),
    ]
    for col, (number, title, description) in zip(steps, explanations):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="kicker">{number}</div>', unsafe_allow_html=True)
                st.markdown(f"### {title}")
                st.markdown(f'<p class="muted">{description}</p>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Model details")
    st.write("**Vectorizer:** TF-IDF")
    st.write("**Classifier:** Logistic Regression")
    st.write("**Task:** Binary sentiment classification (positive / negative)")
    st.info("The model may misread sarcasm, mixed opinions, subtle context, or reviews outside the IMDB domain.")

st.markdown("""
<div class="footer">
  CINESENSE · IMDB MOVIE REVIEW SENTIMENT ANALYSIS<br>
  Built with Python and Streamlit · Predictions are estimates, not guarantees.<br>
  <a href="https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis" target="_blank" rel="noopener noreferrer">💻 View source code on GitHub</a>
</div>
""", unsafe_allow_html=True)
