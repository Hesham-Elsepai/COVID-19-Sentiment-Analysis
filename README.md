# COVID-19 Twitter Sentiment Analysis

## Project Overview

This project focuses on analyzing public sentiment toward COVID-19 through Twitter text data using Natural Language Processing (NLP) and Deep Learning techniques.

The project implements and compares three sentiment classification models:

- **Simple RNN**
- **Bidirectional LSTM (BiLSTM)**
- **DistilBERT**

A Streamlit web application provides an interactive interface for predicting sentiment and exploring model performance.

## Models Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Simple RNN | 43.88% | 20.33% | 27.00% |
| BiLSTM | 83.54% | 82.36% | 84.00% |
| DistilBERT | 90.78% | 90.04% | 90.75% |

DistilBERT achieved the best overall performance among the evaluated models.

## Features

- Individual sentiment prediction.
- Three sentiment classes: Negative, Neutral, and Positive.
- Batch sentiment analysis.
- Comparison between trained models.
- Confidence scores and class probabilities.
- Interactive Streamlit dashboard.
- Model evaluation and performance visualization.

## Technologies Used

- Python
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Pandas and NumPy
- NLTK
- Streamlit
- Matplotlib and Seaborn

## Project Structure

```text
COVID-19-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── .gitignore
├── .gitattributes
│
└── saved_models/
    ├── distilbert_sentiment_model/
    ├── rnn_model.keras
    ├── lstm_model.keras
    ├── keras_tokenizer.pkl
    ├── label_encoder.pkl
    ├── sequence_config.json
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── distilbert_classification_report.csv
    └── distilbert_confusion_matrix.csv
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hesham-Elsepai/COVID-19-Sentiment-Analysis.git

cd COVID-19-Sentiment-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download Git LFS files

```bash
git lfs install
git lfs pull
```

### 6. Run the application

```bash
streamlit run app.py
```

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Application

The Streamlit application allows users to enter text, select a trained model, and obtain sentiment predictions with confidence scores.

## Author

**Hesham Elsepai**

GitHub: [Hesham-Elsepai](https://github.com/Hesham-Elsepai)

---

*COVID-19 Sentiment Analysis — Natural Language Processing Project*
