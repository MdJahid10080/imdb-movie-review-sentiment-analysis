# 🎬 CineSense — IMDB Movie Review Sentiment Analysis

CineSense is an NLP-powered web application that predicts whether an IMDB movie review expresses **positive** or **negative** sentiment. It combines text preprocessing, TF-IDF feature extraction, and a trained Logistic Regression classifier in an interactive Streamlit interface.

<p align="center">
  <a href="https://imdb-movie-review-sentiment-analysis-7m6etw86hxt5zzissvys26.streamlit.app/"><strong>🚀 Try the Live CineSense App</strong></a>
  &nbsp; | &nbsp;
  <a href="https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis"><strong>💻 View GitHub Repository</strong></a>
</p>

---

## ✨ Features

- **Interactive workspace navigation** — switch between Sentiment Studio, Try Sample Reviews, and Behind the Model using clickable navigation controls.
- **Live sentiment analysis** — submit your own movie review and receive a Positive or Negative prediction.
- **Prediction confidence** — view the model's estimated probability for its predicted class when the classifier supports probability output.
- **Probability breakdown** — compare the Negative and Positive class probabilities.
- **Ready-to-use examples** — load positive, negative, or mixed sample reviews directly into Sentiment Studio.
- **Session history** — revisit up to the five most recent analyses during the current app session.
- **Two visual themes** — choose Midnight (Noir Cinema) or Cinema Light.
- **Model explainer** — explore the text-cleaning, TF-IDF, and Logistic Regression workflow.

## 🧠 How it works

1. **Collect and inspect data** — use the project notebook to load and explore the IMDB movie-review dataset.
2. **Preprocess text** — normalize review text, remove HTML tags and unwanted characters, and clean whitespace using the notebook's preprocessing workflow.
3. **Extract features** — transform cleaned text into numerical features with TF-IDF.
4. **Train the classifier** — fit a Logistic Regression model on the training features.
5. **Evaluate the model** — assess predictions on held-out test data using the evaluation steps in the notebook.
6. **Save the trained artifacts** — export the fitted classifier and TF-IDF vectorizer as pickle files.
7. **Predict in the app** — the Streamlit app loads those artifacts, transforms a submitted review, and predicts its sentiment.

**Model components**

| Component | Used for |
|---|---|
| TF-IDF Vectorizer | Converts review text into numerical features |
| Logistic Regression | Predicts positive or negative sentiment |
| Streamlit | Provides the interactive web interface |
| Python | Application and NLP implementation |

## 🖥️ Live application and source code

- **🚀 Try the deployed model:** [Open CineSense Live](https://imdb-movie-review-sentiment-analysis-7m6etw86hxt5zzissvys26.streamlit.app/)
- **💻 Explore the source code:** [CineSense GitHub Repository](https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis)

The app is hosted on Streamlit Community Cloud:

**[Open CineSense](https://imdb-movie-review-sentiment-analysis-7m6etw86hxt5zzissvys26.streamlit.app/)**

Choose a theme in the sidebar, then use the navigation controls to open one of the three workspaces:

- **Sentiment Studio** — enter a review and analyze it.
- **Try Sample Reviews** — load an example review into the analyzer.
- **Behind the Model** — learn about the model pipeline and its components.

## 📁 Repository structure

```text
imdb-movie-review-sentiment-analysis/
├── app.py
├── model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── IMDB_NLP_Complete_With_Deployment_Files.ipynb
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Streamlit application and interactive user interface |
| `model.pkl` | Trained Logistic Regression classifier |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer used by the classifier |
| `requirements.txt` | Python package dependencies |
| `IMDB_NLP_Complete_With_Deployment_Files.ipynb` | End-to-end notebook for data exploration, preprocessing, training, evaluation, and model export |
| `README.md` | Project documentation |

## ⚙️ Run locally

### 1. Clone the repository

```bash
git clone https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis.git
cd imdb-movie-review-sentiment-analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) that you can open in your browser.

**Important:** Keep both `model.pkl` and `tfidf_vectorizer.pkl` in the repository root beside `app.py`. The app requires both files to run predictions.

## ☁️ Deploy with Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in using GitHub.
3. Select **Create app** (or **New app**).
4. Choose the repository `MdJahid10080/imdb-movie-review-sentiment-analysis`.
5. Select the `main` branch.
6. Set the main file path to `app.py`.
7. Use Python 3.11 if configuring the app's Python version.
8. Deploy the application.

The deployed app is available at the [CineSense Live Demo](https://imdb-movie-review-sentiment-analysis-7m6etw86hxt5zzissvys26.streamlit.app/). The complete source code and deployment files are available in the [GitHub repository](https://github.com/MdJahid10080/imdb-movie-review-sentiment-analysis).

## 📦 Dependencies

The current `requirements.txt` specifies:

- Streamlit: `>=1.40,<2.0`
- NumPy: `>=2.0,<3.0`
- scikit-learn: `==1.9.0`

Install the versions declared in `requirements.txt` to keep the runtime aligned with the repository configuration.

## ⚠️ Model compatibility and security

The model and vectorizer are serialized Python pickle files. Pickle artifacts can be sensitive to Python and library versions, especially scikit-learn and NumPy. If loading an artifact fails after deployment, check the versions used when the artifacts were created and align the deployment environment with those versions.

**Only load pickle files from a source you trust.** Deserializing an untrusted pickle file can execute arbitrary code.

## 🔎 Limitations

- The classifier is a binary sentiment model; it does not provide a full explanation of a review.
- Sarcasm, irony, mixed opinions, and context-dependent language can be difficult to classify.
- Reviews that differ substantially from the model's training data may produce less reliable predictions.
- A confidence score is the model's estimated probability for its selected class, not a guarantee that the prediction is correct.

## 🛠️ Built with

Python · Streamlit · NLP · TF-IDF · Logistic Regression · scikit-learn

---

<p align="center">
  <strong>CineSense</strong><br>
  Feel the movie. Decode the review.
</p>
