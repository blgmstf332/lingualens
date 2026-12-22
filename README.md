# LinguaLens

**Multilingual Short-Text Language Detection**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-E88A22?style=flat-square)
![NLP](https://img.shields.io/badge/NLP-287B50?style=flat-square)
![TF-IDF](https://img.shields.io/badge/TF--IDF-555555?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-C94343?style=flat-square)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-6536BD?style=flat-square)

## Project Overview

LinguaLens is a multilingual natural language processing application designed to identify the language of short text inputs using machine learning. The project compares word-level and character-level TF-IDF representations combined with Logistic Regression, with particular attention to short-text classification and error analysis.

## Supported Languages

| Language | Code |
|---|---|
| Turkish | TR |
| English | EN |
| German | DE |
| French | FR |

## Key Features

- Multilingual text classification.
- Memory-efficient reservoir sampling.
- Short-text-focused training dataset.
- Unicode normalization and duplicate detection.
- Word and character n-gram comparison.
- Length-based performance evaluation.
- Comparative error analysis.
- Interactive Streamlit interface and CLI prediction.
- Unsupported-language check that can answer "I do not recognise this language".

## Dataset

Mozilla Common Voice Text Language Identification Dataset.

| Split | Samples | Share |
|---|---:|---:|
| Training | 32,000 | 80% |
| Validation | 4,000 | 10% |
| Test | 4,000 | 10% |
| Total | 40,000 | 100% |

Samples per language: 10,000.

[Original dataset source](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882)

## Short-Text Dataset Engineering

| Text length | Training samples per language |
|---|---:|
| 1–3 words | 2,000 |
| 4–7 words | 3,000 |
| 8–15 words | 3,000 |

The training dataset is balanced across four languages. Normalized duplicate texts and overlaps with the validation and test sets are excluded during short-focused training data preparation.

## Machine Learning Architecture

```mermaid
flowchart TD
    A[Common Voice Dataset] --> B[Sampling and Data Preparation]
    B --> C["Word TF-IDF: N-grams 1–2"]
    B --> D["Character TF-IDF: N-grams 2–5"]
    C --> E[Logistic Regression]
    D --> F[Logistic Regression]
    E --> G[Evaluation and Model Selection]
    F --> G
    G --> H[Streamlit and CLI Prediction]
```

## Model Configuration

| Parameter | Word model | Character model |
|---|---|---|
| Analyzer | word | char_wb |
| N-gram range | 1–2 | 2–5 |
| Max features | 30,000 | 50,000 |
| Min document frequency | 2 | 2 |
| Classifier | Logistic Regression | Logistic Regression |
| Max iterations | 300 | 300 |

## Model Performance
![LinguaLens model performance visualization](assets/model-performance.svg)

This chart shows the test Macro F1 of both models on all test texts and on the 1–3 word subset. The subset has only 105 texts, 74 of them Turkish, so the small gap between the models there is not statistically meaningful.

| Model | Reported Test Macro F1 |
|---|---:|
| Word N-gram + Logistic Regression | 0.9965 |
| Character N-gram + Logistic Regression | **0.9983** |

The character model achieved a reported Macro F1 of **0.8793** on the subset of test texts containing 1–3 words.

Character-level features achieved the highest reported overall test performance. However, very short texts remain more challenging because of limited linguistic context.

## Effect of Text Length

To isolate length, fragments of 1–8 words were cut from the same 2,112 test sentences and scored by both models:

| Words | Character model Macro F1 | Word model Macro F1 |
|---|---:|---:|
| 1 | **0.869** | 0.665 |
| 2 | **0.961** | 0.865 |
| 3 | **0.984** | 0.953 |
| 8 | 0.999 | 1.000 |

![Macro F1 by text length](reports/length_experiment/uzunluk_macro_f1.png)

Cut fragments are not natural short texts. Method, confidence intervals, the MASSIVE results and limitations (in Turkish): `reports/length_experiment/NOTLAR.md`. To reproduce: `python src/length_experiment.py --massive data/raw/massive/1.1/data`.

## Unsupported-Language Check

A separate check runs before the four-language model, which is unchanged. Texts mostly in a non-Latin script are rejected by rule. For Latin-script texts, an auxiliary character TF-IDF + Logistic Regression model scores how likely the text is to be in one of the four languages; thresholds per text length were chosen on validation data. Scores are not calibrated confidence.

Held-out test results (MASSIVE 1.1 test split and this project's test split, Latin-script languages only):

| Words | Unsupported text rejected (25 languages seen in training) | Same languages, held out of training | Supported text wrongly rejected |
|---|---:|---:|---:|
| 1 | 45.5% | 41.2% | 3.7% |
| 2–3 | 92.9% | 72.6% | 5.1% |
| 4–7 | 99.4% | 90.1% | 1.9% |
| 8+ | 99.9% | 96.5% | 0.7% |

Close relatives are the main weakness: with Azerbaijani held out of training, only 12% of its texts are rejected. The training data includes accent-stripped copies of texts in every language, so Turkish typed without Turkish letters ("Bugun hava cok guzel") is recognised: 3.6% of such test texts are wrongly rejected, against 15.8% without these copies (1.6% when written normally). Full results: `reports/language_gate_metrics.json`.

To reproduce, extract [MASSIVE 1.1](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) (CC BY 4.0) to `data/raw/massive/`; the optional `--udhr` test uses the `declaration` folder of the npm package `udhr` 6.0.0:

```bash
python src/train_language_gate.py --massive data/raw/massive/1.1/data
python src/evaluate_language_gate.py --massive data/raw/massive/1.1/data
```

## Example Predictions

| Example input | Expected language |
|---|---|
| Bugün hava çok güzel. | Turkish |
| How are you today? | English |
| Guten Morgen! | German |
| Bonjour, comment allez-vous? | French |

Illustrative inputs, not independently executed predictions.

## Repository Structure

```text
lingualens/
├── .streamlit/config.toml
├── assets/model-performance.svg
├── notebooks/01_data_exploration.ipynb
├── models/
│   ├── language_detector_char.joblib
│   └── language_gate.joblib
├── reports/
│   ├── test_results.json
│   ├── language_gate_metrics.json
│   └── length_experiment/
├── src/
│   ├── data_exploration.py
│   ├── prepare_dataset.py
│   ├── prepare_short_dataset.py
│   ├── train_baseline.py
│   ├── save_test_results.py
│   ├── length_experiment.py
│   ├── gate_data.py
│   ├── train_language_gate.py
│   ├── evaluate_language_gate.py
│   ├── language_gate.py
│   ├── csv_input.py
│   ├── lingualens_app.py
│   ├── predict.py
│   └── web_app.py
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

## Installation & Usage

```bash
git clone https://github.com/blgmstf332/lingualens.git
cd lingualens
python -m pip install -r requirements.txt
python -m streamlit run src/lingualens_app.py
```

Python 3.12 or newer is required. The trained models are included, so the application runs without the dataset.

### Reproducing the Training

Download and extract the dataset to:

`data/raw/mcv_text_lid/mcv_text_lid.tsv`

Prepare the dataset and train the models:

```bash
python src/prepare_dataset.py
python src/prepare_short_dataset.py
python src/train_baseline.py
```

Run the tests (`pip install pytest` first):

```bash
python -m pytest
```

Alternatively, use the command-line interface:

```bash
python src/predict.py
```

The dataset is not tracked in Git: it is published as CC0, but the Common Voice releases it derives from ask users not to re-host them. The word model is not tracked either; `src/length_experiment.py` retrains it when it is missing.

## Limitations & Future Improvements

- Extend support to additional languages.
- Improve unsupported-language detection for single words and close relatives of the supported languages (e.g. Gagauz, Crimean Tatar, Scots).
- Improve classification of ambiguous and extremely short texts.
- Evaluate multilingual and code-switched inputs.
- Validate generalization on independent real-world datasets.
- Compare classical models with transformer-based approaches.

## Author

**Mustafa Kılıç**

Computer Engineering Student — Artificial Intelligence, Machine Learning & Data Science

[GitHub](https://github.com/blgmstf332)
