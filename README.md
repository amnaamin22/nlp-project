# Movie AI-Framing Classifier — NLP Multiclass Project

A four-class NLP classifier that predicts how a movie plot summary frames Artificial Intelligence: **benefit**, **threat**, **mixed**, or **neutral**.

- **Live app:** https://movie-ai-framing-classifier-h78wdvjgkpyu7waezkgg7d.streamlit.app/
- **GitHub:** https://github.com/itsmeamna/movie-ai-framing-classifier

## Dataset

- **Dataset:** All AI Movies (`core` subset)
- **Source:** https://huggingface.co/datasets/prateek-0-gupta/allaimovies
- **CSV:** `allaimovies_core.csv`
- **Input column:** `overview` (movie plot summary)
- **Target column:** `frame`
- **Raw size:** 2,015 records
- **After cleaning:** 2,004 records
- **Classes:** 4 — benefit, threat, mixed, neutral

Class counts after cleaning:

| Class | Samples |
|---|---:|
| mixed | 663 |
| threat | 595 |
| benefit | 514 |
| neutral | 232 |

## NLP pipeline

1. Select the `overview` and `frame` columns.
2. Remove rows with missing text and duplicate records.
3. Preprocess text using the shared `preprocess.py` function:
   - lowercase text;
   - retain alphabetic tokens;
   - remove English stop words while **keeping negations** such as `not`, `no`, and `never`;
   - apply Porter stemming.
4. Split the data into training and testing sets using a stratified 80/20 split and `random_state=42`.
5. Convert text to TF-IDF features using unigrams, bigrams and trigrams (`min_df=2`, up to 30,000 features).
6. Train and compare four multiclass classifiers.
7. Evaluate accuracy, weighted precision, weighted recall, weighted F1, macro F1, classification reports and confusion matrices.
8. Select the model with the highest macro F1 and save the model and vectorizer.

**Note:** This revised pipeline uses Porter stemming, not POS-based lemmatization. Stemming is deterministic and does not require downloading NLTK corpora or tagger files when the Streamlit app starts.

## Model comparison

The results below come from the included dataset, using the same stratified 80/20 holdout split.

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (balanced) | 0.4763 | 0.4716 | 0.4763 | 0.4736 | **0.4378** |
| Complement Naive Bayes | 0.4613 | 0.4688 | 0.4613 | 0.4455 | 0.4025 |
| Decision Tree (balanced) | 0.3691 | 0.3803 | 0.3691 | 0.3734 | 0.3445 |
| Multinomial Naive Bayes | 0.4514 | 0.4274 | 0.4514 | 0.3923 | 0.3221 |

**Selected model:** balanced Logistic Regression, because it achieved the highest macro F1 (0.4378) among the four tested models. Macro F1 is included because the four classes are not equally represented.

The selected model's test-set class metrics:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| benefit | 0.48 | 0.49 | 0.48 | 103 |
| mixed | 0.47 | 0.48 | 0.47 | 133 |
| neutral | 0.26 | 0.22 | 0.24 | 46 |
| threat | 0.55 | 0.56 | 0.56 | 119 |

The `neutral` class remains difficult to identify. The revised model does predict some neutral examples correctly, but performance is still modest. Plot summaries can be short and the framing categories overlap.

## Important dataset limitation

The dataset card describes the `frame` labels as AI-generated. They should therefore be treated as noisy/subjective labels rather than verified human judgments. Model predictions are estimates, not definitive interpretations of a film.

## Project files

| File | Purpose |
|---|---|
| `fa24-bbd-012_nlp.ipynb` | Complete exploration, preprocessing, model training and evaluation |
| `allaimovies_core.csv` | Dataset used for the project |
| `preprocess.py` | Shared preprocessing function |
| `app.py` | Streamlit prediction interface |
| `models/classifier.joblib` | Trained balanced Logistic Regression model |
| `models/vectorizer.joblib` | Fitted TF-IDF vectorizer |
| `outputs/` | Model comparison, confusion matrices and class distribution plots |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the project folder to a GitHub repository.
2. In Streamlit Community Cloud, create a new app and select that repository.
3. Set the branch to `main` and the app file to `app.py`.
4. Deploy and test all four classes with sample plot summaries.

The app loads the saved model and vectorizer; it does not retrain the model during startup.
