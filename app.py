import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import torch
import nltk
import emoji
import contractions
import re
import pickle
import json

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification


st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("COVID-19 Sentiment Analysis")

st.write("Analyze the sentiment of your text using Deep Learning and Transformer Models.")

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "saved_models"

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "nor", "never"}

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    text = text.lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"@\w+", " ", text)

    text = contractions.fix(text)

    text = emoji.replace_emoji(text, replace=" ")

    text = re.sub(r"#", "", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    tokens = wordpunct_tokenize(text)

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


@st.cache_resource
def load_common_assets():
    with open(MODEL_DIR / "keras_tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    with open(MODEL_DIR / "label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    with open(MODEL_DIR / "sequence_config.json", "r") as file:
        config = json.load(file)

    return tokenizer, label_encoder, config


@st.cache_resource
def load_keras_model(model_file):
    return tf.keras.models.load_model(
        MODEL_DIR / model_file,
        compile=False
    )


@st.cache_resource
def load_bert_model():
    bert_path = MODEL_DIR / "distilbert_sentiment_model"

    bert_tokenizer = AutoTokenizer.from_pretrained(
        str(bert_path),
        local_files_only=True
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        str(bert_path),
        local_files_only=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bert_model.to(device)
    bert_model.eval()

    return bert_tokenizer, bert_model, device


tokenizer, label_encoder, sequence_config = load_common_assets()

model_choice = st.selectbox(
    "Choose Model",
    ["Simple RNN", "BiLSTM", "DistilBERT"]
)

user_text = st.text_area(
    "Enter your tweet or text",
    height=150
)

if st.button("Predict Sentiment", use_container_width=True):

    if not user_text.strip():
        st.warning("Please enter some text.")

    else:
        with st.spinner("Analyzing your text..."):

            if model_choice in ["Simple RNN", "BiLSTM"]:

                clean_text = preprocess_text(user_text)

                if not clean_text:
                    st.warning("No valid words remain after preprocessing.")

                else:
                    text_sequence = tokenizer.texts_to_sequences(
                        [clean_text]
                    )

                    padded_text = pad_sequences(
                        text_sequence,
                        maxlen=sequence_config["max_len"],
                        padding="post",
                        truncating="post"
                    )

                    if model_choice == "Simple RNN":
                        model = load_keras_model("rnn_model.keras")
                    else:
                        model = load_keras_model("lstm_model.keras")

                    probabilities = model.predict(
                        padded_text,
                        verbose=0
                    )[0]

            else:
                bert_tokenizer, bert_model, device = load_bert_model()

                inputs = bert_tokenizer(
                    user_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                with torch.no_grad():
                    outputs = bert_model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=1
                    ).cpu().numpy()[0]

            if model_choice == "DistilBERT" or (
                model_choice in ["Simple RNN", "BiLSTM"] and clean_text
            ):

                predicted_index = int(np.argmax(probabilities))

                predicted_label = label_encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = probabilities[predicted_index] * 100

                st.divider()

                st.subheader("Prediction Result")

                st.success(
                    f"Predicted Sentiment: {predicted_label}"
                )

                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

                probability_df = pd.DataFrame({
                    "Sentiment": label_encoder.classes_,
                    "Probability": probabilities * 100
                })

                st.subheader("Class Probabilities")

                st.dataframe(
                    probability_df.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    probability_df.set_index("Sentiment")
                )

st.divider()

st.caption("Sentiment Analysis using RNN, BiLSTM and DistilBERT")