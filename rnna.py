"""
Streamlit app for IMDb Movie Review Sentiment Analysis using a SimpleRNN model.

Before running this app, run the RNN.ipynb notebook end-to-end so that it
produces the file `sentiment_rnn_model.keras` (see the "Save Model for
Streamlit Deployment" cell). Place that file in the same folder as this
script (or update MODEL_PATH below).

Run locally with:
    streamlit run app.py
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------
# Config (must match training)
# ----------------------------
MODEL_PATH = "sentiment_rnn_model.keras"
VOCAB_SIZE = 10000
MAX_LENGTH = 200

st.set_page_config(page_title="IMDb Sentiment Analyzer", page_icon="🎬", layout="centered")


# ----------------------------
# Cached resources
# ----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_word_index():
    # Same mapping used to build the IMDb dataset: shift by +3 to
    # reserve indices 0-3 for special tokens.
    raw_index = imdb.get_word_index()
    word_index = {word: (index + 3) for word, index in raw_index.items()}
    word_index["<PAD>"] = 0
    word_index["<START>"] = 1
    word_index["<UNK>"] = 2
    word_index["<UNUSED>"] = 3
    return word_index


def encode_review(text, word_index, vocab_size=VOCAB_SIZE, max_length=MAX_LENGTH):
    """Convert raw review text into a padded integer sequence, the same
    way the IMDb dataset itself is encoded."""
    tokens = text.lower().split()
    encoded = [1]  # <START> token
    for word in tokens:
        idx = word_index.get(word, 2)  # 2 = <UNK>
        if idx >= vocab_size:
            idx = 2
        encoded.append(idx)
    return pad_sequences([encoded], maxlen=max_length)


def predict_sentiment(text, model, word_index, threshold=0.5):
    encoded = encode_review(text, word_index)
    prob = float(model.predict(encoded, verbose=0)[0][0])
    label = "Positive" if prob > threshold else "Negative"
    return label, prob


# ----------------------------
# UI
# ----------------------------
st.title("🎬 IMDb Movie Review Sentiment Analyzer")
st.write(
    "This app uses a **SimpleRNN** model trained on the IMDb movie review "
    "dataset to classify a review as **Positive** or **Negative**."
)

with st.spinner("Loading model..."):
    try:
        model = load_model()
        word_index = load_word_index()
        model_ready = True
    except Exception as e:
        model_ready = False
        st.error(
            f"Could not load the model from `{MODEL_PATH}`. "
            f"Make sure you've run the notebook's save-model cell and that "
            f"the file is in the same folder as this app.\n\nError: {e}"
        )

st.divider()

review_text = st.text_area(
    "Enter a movie review:",
    height=150,
    placeholder="Type or paste a movie review here...",
)

col1, col2 = st.columns([1, 3])
with col1:
    analyze_clicked = st.button("Analyze Sentiment", type="primary", disabled=not model_ready)

if analyze_clicked:
    if not review_text.strip():
        st.warning("Please enter a review before analyzing.")
    else:
        label, prob = predict_sentiment(review_text, model, word_index)
        confidence = prob if label == "Positive" else 1 - prob

        if label == "Positive":
            st.success(f"**Predicted Sentiment: {label} 😊**")
        else:
            st.error(f"**Predicted Sentiment: {label} 😞**")

        st.progress(confidence)
        st.write(f"Confidence: **{confidence * 100:.2f}%** (raw model score: {prob:.4f})")

st.divider()

with st.expander("Try example reviews"):
    examples = [
        "This movie was absolutely fantastic, the acting was great and I loved every minute of it",
        "Waste of time. Terrible plot, bad acting, and a boring storyline throughout",
        "One of the best films I have seen in years, truly a masterpiece",
        "I was very disappointed, the movie was dull and way too long",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["prefill"] = ex
            st.rerun()

    if "prefill" in st.session_state:
        st.info(f"Selected: {st.session_state['prefill']}")

st.caption(
    "Model: Embedding → SimpleRNN(64) → Dense(32, relu) → Dense(1, sigmoid), "
    f"trained on {VOCAB_SIZE:,} vocab words, sequences padded/truncated to {MAX_LENGTH} tokens."
)
