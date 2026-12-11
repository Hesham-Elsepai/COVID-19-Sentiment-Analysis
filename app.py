
import os
import re
import pickle
import json

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import torch

from tensorflow.keras.preprocessing.sequence import pad_sequences

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import accuracy_score


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="COVID-19 Sentiment Analyzer",
    page_icon="🦠",
    layout="wide"
)

MODEL_DIR = "saved_models"

DISTILBERT_DIR = os.path.join(
    MODEL_DIR,
    "distilbert_sentiment_model"
)

# =========================================================
# 2. LOAD SAVED CONFIGURATION
# =========================================================

with open(os.path.join(MODEL_DIR, "sequence_config.json"), "r") as f:
    config = json.load(f)

MAX_WORDS = config["max_words"]
MAX_LEN = config["max_len"]

CLASSES = config["classes"]

# =========================================================
# 3. LOAD LABEL ENCODER AND KERAS TOKENIZER
# =========================================================

@st.cache_resource
def load_keras_assets():

    with open(
        os.path.join(MODEL_DIR, "keras_tokenizer.pkl"),
        "rb"
    ) as f:
        tokenizer = pickle.load(f)

    with open(
        os.path.join(MODEL_DIR, "label_encoder.pkl"),
        "rb"
    ) as f:
        label_encoder = pickle.load(f)

    return tokenizer, label_encoder


# =========================================================
# 4. LOAD RNN AND LSTM MODELS
# =========================================================

@st.cache_resource
def load_keras_models():

    rnn = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "rnn_model.keras")
    )

    lstm = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "lstm_model.keras")
    )

    return rnn, lstm


# =========================================================
# 5. LOAD DISTILBERT
# =========================================================

@st.cache_resource
def load_distilbert():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bert_tokenizer = AutoTokenizer.from_pretrained(
        DISTILBERT_DIR
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        DISTILBERT_DIR
    )

    bert_model.to(device)
    bert_model.eval()

    return bert_tokenizer, bert_model, device


# =========================================================
# 6. TEXT PREPROCESSING FOR RNN AND LSTM
# =========================================================

import nltk
import contractions

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

@st.cache_resource
def load_nlp_resources():

    for resource in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(
                "corpora/" + resource
            )
        except LookupError:
            nltk.download(resource, quiet=True)

    stop_words = set(stopwords.words("english"))

    # Preserve sentiment-related negations
    negations = {"not", "no", "nor", "never"}

    stop_words = stop_words - negations

    lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer


def clean_text(text):

    text = str(text).lower()

    # Expand contractions
    text = contractions.fix(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove usernames
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol but preserve the word
    text = text.replace("#", "")

    # Keep alphabetic words
    words = re.findall(r"\b[a-z]+\b", text)

    stop_words, lemmatizer = load_nlp_resources()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            cleaned_words.append(
                lemmatizer.lemmatize(word)
            )

    return " ".join(cleaned_words)


# =========================================================
# 7. RNN AND LSTM PREDICTION
# =========================================================

def predict_keras(texts, model, tokenizer):

    cleaned_texts = [
        clean_text(text) for text in texts
    ]

    sequences = tokenizer.texts_to_sequences(
        cleaned_texts
    )

    padded = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded,
        verbose=0
    )

    return probabilities


# =========================================================
# 8. DISTILBERT PREDICTION
# =========================================================

def predict_bert(texts, bert_tokenizer, bert_model, device):

    probabilities_list = []

    batch_size = 16

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        encoded = bert_tokenizer(
            [str(text) for text in batch],
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.no_grad():

            outputs = bert_model(**encoded)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

        probabilities_list.extend(
            probabilities.cpu().numpy()
        )

    return np.array(probabilities_list)


# =========================================================
# 9. MODEL PREDICTION FUNCTION
# =========================================================

def predict_sentiment(texts, model_name):

    if model_name == "Simple RNN":

        probabilities = predict_keras(
            texts,
            rnn_model,
            keras_tokenizer
        )

    elif model_name == "BiLSTM":

        probabilities = predict_keras(
            texts,
            lstm_model,
            keras_tokenizer
        )

    else:

        probabilities = predict_bert(
            texts,
            bert_tokenizer,
            bert_model,
            bert_device
        )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    labels = label_encoder.inverse_transform(
        predictions
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    return labels, confidence, probabilities


# =========================================================
# 10. LOAD ALL MODELS
# =========================================================

try:

    keras_tokenizer, label_encoder = load_keras_assets()

    rnn_model, lstm_model = load_keras_models()

    bert_tokenizer, bert_model, bert_device = load_distilbert()

    st.sidebar.success("All models loaded successfully")

    st.sidebar.write(
        f"Device: {bert_device}"
    )

except Exception as e:

    st.error(f"Error loading models: {e}")

    st.stop()


# =========================================================
# 11. SIDEBAR
# =========================================================

st.sidebar.title("🦠 COVID-19 Analyzer")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Sentiment Prediction",
        "Batch Analysis",
        "Model Comparison"
    ]
)

# =========================================================
# 12. HOME PAGE
# =========================================================

if page == "Home":

    st.title("COVID-19 Sentiment Analysis")
    st.subheader("Natural Language Processing Project")

    st.write(
        """
        Analyze public sentiment related to COVID-19
        using three different deep learning architectures.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models", "3")
    col2.metric("Classes", "3")
    col3.metric("Best Accuracy", "90.78%")

    st.divider()

    st.subheader("Available Models")

    st.markdown(
        """
        - **Simple RNN:** Recurrent neural network.
        - **BiLSTM:** Bidirectional Long Short-Term Memory.
        - **DistilBERT:** Transformer-based language model.
        """
    )

    st.info(
        "Choose Sentiment Prediction from the sidebar "
        "to analyze a tweet."
    )


# =========================================================
# 13. SINGLE SENTIMENT PREDICTION
# =========================================================

elif page == "Sentiment Prediction":

    st.title("Sentiment Prediction")

    selected_model = st.selectbox(
        "Select Model",
        ["Simple RNN", "BiLSTM", "DistilBERT"]
    )

    user_text = st.text_area(
        "Enter a tweet or text:",
        height=150,
        placeholder="Enter your COVID-19 related tweet here..."
    )

    if st.button("Analyze Sentiment", type="primary"):

        if not user_text.strip():

            st.warning("Please enter some text.")

        else:

            with st.spinner("Analyzing sentiment..."):

                labels, confidence, probabilities = predict_sentiment(
                    [user_text],
                    selected_model
                )

            predicted_label = labels[0]
            predicted_confidence = confidence[0]

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Sentiment",
                predicted_label
            )

            col2.metric(
                "Confidence",
                f"{predicted_confidence * 100:.2f}%"
            )

            st.subheader("Class Probabilities")

            probability_df = pd.DataFrame({
                "Sentiment": CLASSES,
                "Probability": probabilities[0] * 100
            })

            st.bar_chart(
                probability_df.set_index("Sentiment")
            )


# =========================================================
# 14. BATCH CSV ANALYSIS
# =========================================================

elif page == "Batch Analysis":

    st.title("Batch Sentiment Analysis")

    st.write(
        "Upload a CSV file containing tweets or text."
    )

    selected_model = st.selectbox(srs
        "Select Model",
        ["Simple RNN", "BiLSTM", "DistilBERT"]
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        text_column = st.selectbox(
            "Select text column",
            df.columns
        )

        if st.button("Analyze Dataset", type="primary"):

            texts = df[text_column].fillna("").astype(str).tolist()

            with st.spinner("Processing dataset..."):

                labels, confidence, probabilities = predict_sentiment(
                    texts,
                    selected_model
                )

            df["Predicted_Sentiment"] = labels

            df["Confidence"] = confidence

            for i, class_name in enumerate(CLASSES):

                df[f"{class_name}_Probability"] = probabilities[:, i]

            st.success("Analysis completed!")

            st.subheader("Prediction Results")

            st.dataframe(
                df,
                use_container_width=True
            )

            st.subheader("Sentiment Distribution")

            st.bar_chart(
                df["Predicted_Sentiment"].value_counts()
            )

            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Results CSV",
                data=csv,
                file_name="sentiment_results.csv",
                mime="text/csv"
            )


# =========================================================
# 15. MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    comparison_path = os.path.join(
        MODEL_DIR,
        "model_comparison.csv"
    )

    if os.path.exists(comparison_path):

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison,
            use_container_width=True
        )

        st.subheader("Performance Visualization")

        chart_data = comparison.set_index("Model")[
            ["Accuracy", "Macro F1", "Weighted F1"]
        ]

        st.bar_chart(chart_data)

        best_model = comparison.loc[
            comparison["Accuracy"].idxmax()
        ]

        st.success(
            f"Best model: {best_model['Model']} "
            f"({best_model['Accuracy'] * 100:.2f}% accuracy)"
        )

    else:

        st.warning("Model comparison file not found.")
