# Opinion Owl: project file flow

This guide follows the project from a fresh checkout to a working dashboard. There are two related paths:

- **Rebuild the research pipeline:** prepare data, train and compare models, then run the comment-prediction notebooks.
- **Run the dashboard:** launch the app and upload an extension CSV. You do not need to run every notebook first if the published DeBERTa model is reachable; the app can download it on first use.

## At a glance

```mermaid
flowchart TD
    A[Fresh checkout] --> B[setup_project.py: dependencies and GloVe]
    B --> C[00_prepare_data.ipynb]
    C --> D[data/processed/combined_train.csv]
    C --> E[data/splits/train_split.csv, validation_split.csv, test_split.csv]
    E --> F[01_train_tfidf.ipynb]
    E --> G[02_train_atae_lstm.ipynb]
    E --> H[03_train_deberta.ipynb]
    F --> I[models/tfidf/]
    G --> J[models/atae_lstm/]
    H --> K[models/deberta_v3_absa/]
    I --> L[04_compare_models.ipynb]
    J --> L
    K --> L
    L --> M[results/model_comparison.csv and best_model.json]
    N[05_extract_aspects.ipynb: sample or real comments] --> O[data/comments/comments_aspects.csv]
    O --> P[06_predict_comments.ipynb]
    I --> P
    J --> P
    K --> P
    P --> Q[results/all_model_predictions.csv and runtime_agreement.csv]
    R[Browser extension] --> S[Reddit comments CSV]
    S --> T[app.py: clean, split, find aspects, predict]
    K -. local model .-> T
    U[Published Hugging Face model] -. fallback download .-> T
    T --> V[Dashboard summary, chart, quotes, downloadable predictions]
```

## 0. Start from a fresh checkout

From the repository root in PowerShell:

1. Install Python and run `python setup_project.py`.
2. Activate the environment with `.venv\Scripts\activate`.
3. In VS Code, select `.venv` as the Python/Jupyter interpreter.

The setup script installs `requirements.txt` and the local package. It downloads `data/embeddings/glove.6B.100d.txt`, which is needed for notebook 02 (ATAE-LSTM), but not for the dashboard itself. The first run of notebook 03 downloads the pretrained DeBERTa base model for fine-tuning.

## 1. Prepare labeled training data

Run [notebooks/00_prepare_data.ipynb](notebooks/00_prepare_data.ipynb).

**Inputs**

- `data/raw/semeval_train.csv`
- `data/raw/reddit_labeled.csv`
- `src/opinion_owl/aspect_patterns.py` (used to find aspects in long comments)

**Outputs**

- `data/processed/combined_train.csv` — cleaned and combined labeled rows.
- `data/splits/train_split.csv`, `validation_split.csv`, `test_split.csv` — fixed, grouped splits shared by all models.
- `data/splits/split_report.json` — counts and a dataset fingerprint.

The split keeps rows from the same original sentence/comment together to reduce train/test leakage.

## 2. Train the three models

Run notebooks 01, 02, and 03 after notebook 00. They all consume the shared train and validation CSVs; they do not train on the test split.

| Notebook | Main inputs | Main outputs |
|---|---|---|
| [01_train_tfidf](notebooks/01_train_tfidf.ipynb) | Train and validation splits | `models/tfidf/tfidf_vectorizer.joblib`, `tfidf_classifier.joblib`, `tfidf_model_info.joblib` |
| [02_train_atae_lstm](notebooks/02_train_atae_lstm.ipynb) | Train and validation splits, `data/embeddings/glove.6B.100d.txt` | `models/atae_lstm/atae_lstm_best.pt`, `atae_lstm_training_history.csv` |
| [03_train_deberta](notebooks/03_train_deberta.ipynb) | Train and validation splits, pretrained DeBERTa-v3 base | `models/deberta_v3_absa/` (fine-tuned weights, tokenizer, label map, metrics and history); scratch checkpoints in `models/deberta_v3_runs/` |

The shared prediction/loading code is in `src/opinion_owl/inference.py`; the ATAE-LSTM architecture and tokenizer are in `src/opinion_owl/atae.py`.

## 3. Evaluate the trained models

Run [notebooks/04_compare_models.ipynb](notebooks/04_compare_models.ipynb) after training. It uses the held-out test split and the shared inference functions.

**Outputs in `results/`**

- `model_comparison.csv` and `best_model.json` — comparison and selected model summary. The dashboard reads `best_model.json` for its optional sidebar metrics.
- `tfidf_test_predictions.csv`, `atae_test_predictions.csv`, `deberta_test_predictions.csv` — test predictions per model.

Run this once models are final; repeated tuning against the test set turns it into validation data.

## 4. Optional: predict on sample or prepared comments

These two notebooks make analysis CSVs; they are not required to upload a CSV to the dashboard.

1. Run [notebooks/05_extract_aspects.ipynb](notebooks/05_extract_aspects.ipynb). By default it creates sample comments and extracts matching aspects using `src/opinion_owl/aspect_patterns.py`. To use prepared comments instead, set `USE_TEST_DATA = False` and provide `data/comments/comments_raw.csv` with `comment_id` and `text` columns.
2. Run [notebooks/06_predict_comments.ipynb](notebooks/06_predict_comments.ipynb). It reads `data/comments/comments_aspects.csv` and runs each available trained model.

Outputs include `results/tfidf_predictions.csv`, `atae_predictions.csv`, `deberta_predictions.csv`, `all_model_predictions.csv`, and `runtime_agreement.csv`. Missing model artifacts are skipped. These files compare the models; the Streamlit app predicts its own uploaded CSV at runtime.

## 5. Produce the working dashboard output

The live product path is:

`extension/` → downloaded CSV → `app.py` → rendered summary and downloadable prediction CSV.

1. Load `extension/` as an unpacked Chrome/Edge extension and export a Reddit thread CSV. The dashboard requires a text column; the extension supplies `text`.
2. From the repository root, run `streamlit run app.py`.
3. Upload the exported CSV and select **Analyse CSV**.

At runtime, `app.py` removes markup, links, short/duplicate comments, splits comments into sentences or clauses, and finds laptop aspects with `src/opinion_owl/aspect_patterns.py`. It sends each `(aspect, text)` pair to `src/opinion_owl/inference.py` for DeBERTa polarity and confidence predictions, then aggregates those rows into the summary, chart, aspect details, and quotes. The UI also offers a download named `opinion_owl_predictions.csv`.

For DeBERTa, inference uses the complete local model in `models/deberta_v3_absa/` when present; otherwise it loads the configured public Hugging Face model (`OPINION_OWL_DEBERTA_MODEL_ID`, defaulting to the project model). Therefore the full 00–06 training sequence is needed to rebuild/evaluate everything, but not simply to run the dashboard when the hosted model is accessible. Training TF-IDF and ATAE-LSTM is only needed for the comparison notebooks.

## Files to know

- `setup_project.py` — environment setup and GloVe download.
- `src/opinion_owl/config.py` — canonical paths for data, models and results.
- `src/opinion_owl/aspect_patterns.py` — rule-based aspect names and phrase patterns.
- `src/opinion_owl/inference.py` — shared model loading and prediction functions.
- `app.py` — upload flow, prediction orchestration, aggregation and Streamlit UI.
- `extension/manifest.json`, `background.js`, `content.js` — browser extension that exports Reddit comments.
- `notebooks/00`–`06` — data, training, evaluation and offline comment-prediction workflow.
