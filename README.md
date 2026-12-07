# IMDB Movie Review Sentiment Analysis

An NLP web application that predicts whether an IMDB movie review expresses **positive** or **negative** sentiment.

## Live application

**Try the deployed app:** [IMDB Movie Review Sentiment Analysis](https://imdb-movie-review-sentiment-analysis-7m6etw86hxt5zzissvys26.streamlit.app/)

The application is hosted on Streamlit Community Cloud. Switch between Midnight and Cinema Light themes, analyze your own review, try interactive sample reviews, inspect class probabilities, and explore the NLP workflow.

## Project files

- `IMDB_NLP_Complete_With_Deployment_Files.ipynb` — end-to-end NLP workflow, preprocessing, TF-IDF, Logistic Regression, evaluation, and model export.
- `model.pkl` — trained Logistic Regression classifier.
- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer.
- `app.py` — themed, multi-tab Streamlit application with interactive predictions, sample reviews, and session history.
- `requirements.txt` — Python dependencies.

## Run locally

1. Clone this repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

Both pickle files must remain in the repository root beside `app.py`.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with GitHub and select **New app**.
3. Choose this repository: `MdJahid10080/imdb-movie-review-sentiment-analysis`.
4. Select branch `main` and main file path `app.py`.
5. In Advanced settings, select Python 3.11 if available.
6. Click **Deploy**. The live app link is listed in the Live application section above.

## Important compatibility note

The pickle files were created from a particular scikit-learn/NumPy environment. If deployment reports a pickle or version compatibility error, check the versions used when the pickle files were created and match those versions in `requirements.txt`. Only load pickle files from this trusted repository because pickle deserialization can execute code.

## Model workflow

1. Load and inspect the IMDB review dataset.
2. Clean review text using the notebook's `clean_text()` function.
3. Convert text into TF-IDF features.
4. Train a Logistic Regression classifier.
5. Evaluate predictions on held-out test data.
6. Save the fitted classifier and vectorizer.
7. Load both saved objects in the Streamlit application for inference.

## Limitations

The model can struggle with sarcasm, mixed sentiment, context-dependent expressions, and reviews from domains unlike the IMDB training data. Its output is a prediction, not a guaranteed interpretation.
