# Language Detector

A polished Streamlit app that detects the language of submitted text using a
machine-learning model. Paste or type a sentence, and the app displays the
recognized language name and its ISO language code.

language_detector.pkl file is more than 1.5 GB so you can download from: https://huggingface.co/Wasiullah79/Language_Detector

## Preview

![Language Detector app showing a detected Urdu sentence](Screenshot.png)

## Features

- Automatic language detection without a language selector
- Warm cream interface with animated multilingual text
- Uses a bundled trained model
- Sample-text and clear controls
- Word-count and language-code result details
- Responsive layout and reduced-motion support

## How it works

1. Text is cleaned by removing URLs, HTML, digits, punctuation, and extra whitespace.
2. The cleaned text is converted to lowercase.
3. Character n-grams from 2 to 4 characters are transformed using TF-IDF.
4. A LinearSVC classifier predicts the language.
5. The label encoder converts the prediction into a language code, while
   `langcodes` provides the English display name.

Predictions are estimates rather than confidence scores. Short, incomplete, or
mixed-language text may be less reliable.

## Dataset

The model was trained on the
[Big Language Detection Dataset](https://www.kaggle.com/datasets/chazzer/big-language-detection-dataset)
from Kaggle, specifically the `sentences.csv` file.

The source dataset is very large and contains sentences from 404 language
codes. To make training practical and reduce the size of the final model, I:

- Randomly shuffled the source data
- Selected up to 5,000 rows per language code
- Retained all available rows for language classes containing fewer than
  5,000 examples
- Used `lan_code` as the target label
- Used `clean_sentences`-style cleaned text as model input

The sampled dataset contains 502,467 rows. Cleaning removed URLs, HTML tags,
digits, punctuation, and repeated whitespace before conversion to lowercase.

## Tech stack

- Python 3.11
- Streamlit
- scikit-learn
- LinearSVC
- TF-IDF character n-grams
- joblib
- langcodes

## Run locally

The repository includes `language_detector.pkl`, so no dataset download is
required to run the app.

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m streamlit run app.py
```

Open `http://localhost:8501` when Streamlit displays the local URL.

## Project structure

```text
LanguageDetector/
├── app.py                  # Streamlit interface
├── language_detector.pkl   # Bundled trained model
├── requirements.txt        # Python dependencies
├── Screenshot.png          # README preview image
├── LanguageDetector.ipynb  # Dataset preparation and model training
└── .streamlit/
    └── config.toml         # Cream language-detector theme
```

## GitHub model-file note

`language_detector.pkl` is approximately 1.54 GB. Standard GitHub repositories
cannot accept a file of that size through a normal push. Before uploading,
consider one of these options:

- Track the model with
  [Git LFS](https://git-lfs.com/) using `*.pkl`
- Store the model in cloud/object storage and download it when the app starts
- Train or export a smaller vectorizer/model if repository size is a priority
