import os
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Sentiment Intelligence", page_icon="💬", layout="wide")

MODEL_ID = os.getenv(
    "SENTIMENT_MODEL",
    "Anupam0012/sentiment-distilbert"
)

@st.cache_resource(show_spinner="Loading the sentiment model...")
def load_classifier(model_id: str):
    return pipeline(
        "sentiment-analysis",
        model=model_id,
        tokenizer=model_id,
        device=-1
    )

st.title("💬 Sentiment Intelligence")
st.caption("Transformer-powered sentiment analysis | Positive / Negative")

with st.sidebar:
    st.header("Model")
    st.code(MODEL_ID, language=None)
    st.info("The default model is binary (positive/negative). It does not predict neutral sentiment.")
    st.markdown("For a fine-tuned model, set the `SENTIMENT_MODEL` environment variable to your Hugging Face model ID.")

text = st.text_area(
    "Enter a sentence or review",
    value="The product is easy to use and works really well.",
    height=140,
    placeholder="Type or paste text here..."
)

max_chars = 4000
if len(text) > max_chars:
    st.warning(f"Text is long. Only the first {max_chars} characters will be analysed.")

col1, col2 = st.columns([1, 3])
with col1:
    analyse = st.button("Analyse sentiment", type="primary", use_container_width=True)

if analyse:
    if not text.strip():
        st.error("Please enter some text first.")
    else:
        try:
            classifier = load_classifier(MODEL_ID)
            result = classifier(text[:max_chars], truncation=True, max_length=256)[0]
            label = result["label"].upper()
            score = float(result["score"])
            st.subheader("Prediction")
            a, b = st.columns(2)
            a.metric("Sentiment", label)
            b.metric("Model confidence", f"{score:.1%}")
            st.progress(score)
            st.caption("Confidence is the model's output score, not a guarantee that the prediction is correct.")
        except Exception as exc:
            st.error("Could not load or run the model. Check the model ID, internet access, and deployment logs.")
            st.exception(exc)

with st.expander("How this demo works"):
    st.markdown("""
    1. Text is passed to a pretrained DistilBERT sequence-classification model.
    2. The tokenizer converts text into model inputs.
    3. The model predicts a positive or negative label.
    4. The interface displays the label and model score.

    This is an inference demo. Fine-tuning and evaluation are provided in
    `notebooks/colab_finetuning.ipynb`.
    """)
