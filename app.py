python
import os
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

# --------------------------------------------------
# 1. Streamlit Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Sentiment Intelligence",
    page_icon="💬",
    layout="wide"
)

# --------------------------------------------------
# 2. Hugging Face Model Configuration
# --------------------------------------------------

MODEL_ID = os.getenv(
    "SENTIMENT_MODEL",
    "Anupam0012/sentiment-distilbert"
)


# --------------------------------------------------
# 3. Load Model and Tokenizer
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading the sentiment model...")
def load_classifier(model_id: str):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id
    )

    # Create sentiment analysis pipeline
    classifier = pipeline(
        task="sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )

    return classifier


# --------------------------------------------------
# 4. Application Header
# --------------------------------------------------

st.title("💬 Sentiment Intelligence")

st.caption(
    "Transformer-powered sentiment analysis | Positive / Negative"
)


# --------------------------------------------------
# 5. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("Model")

    st.code(MODEL_ID, language=None)

    st.info(
        "The default model is binary (positive/negative). "
        "It does not predict neutral sentiment."
    )

    st.markdown(
        "This application uses a Hugging Face "
        "DistilBERT sequence-classification model."
    )


# --------------------------------------------------
# 6. User Text Input
# --------------------------------------------------

text = st.text_area(
    "Enter a sentence or review",
    value="The product is easy to use and works really well.",
    height=140,
    placeholder="Type or paste text here..."
)

max_chars = 4000

if len(text) > max_chars:

    st.warning(
        f"Text is long. Only the first {max_chars} "
        "characters will be analysed."
    )


# --------------------------------------------------
# 7. Analyse Button
# --------------------------------------------------

col1, col2 = st.columns([1, 3])

with col1:

    analyse = st.button(
        "Analyse sentiment",
        type="primary",
        use_container_width=True
    )


# --------------------------------------------------
# 8. Sentiment Prediction
# --------------------------------------------------

if analyse:

    if not text.strip():

        st.error("Please enter some text first.")

    else:

        try:

            classifier = load_classifier(MODEL_ID)

            # Tokenize the input text
            tokenizer = classifier.tokenizer

            inputs = tokenizer(
                text[:max_chars],
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            # Remove unsupported input if present
            inputs.pop("token_type_ids", None)

            # Run model prediction directly
            with torch.no_grad():

                outputs = classifier.model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                )

                predicted_class = torch.argmax(
                    probabilities,
                    dim=-1
                ).item()

                score = probabilities[0][predicted_class].item()

            # Get label from model configuration
            label = classifier.model.config.id2label[
                predicted_class
            ].upper()

            st.subheader("Prediction")

            a, b = st.columns(2)

            a.metric("Sentiment", label)

            b.metric(
                "Model confidence",
                f"{score:.1%}"
            )

            st.progress(score)

            st.caption(
                "Confidence is the model's output score, "
                "not a guarantee that the prediction is correct."
            )

        except Exception as exc:

            st.error(
                "Could not load or run the model. "
                "Check the model ID, internet access, "
                "model files and deployment logs."
            )

            st.exception(exc)


# --------------------------------------------------
# 9. Project Information
# --------------------------------------------------

with st.expander("How this demo works"):

    st.markdown("""
    1. Text is passed to a DistilBERT sequence-classification model.
    2. The tokenizer converts text into model inputs.
    3. Unsupported token_type_ids are removed.
    4. The model calculates sentiment probabilities.
    5. The application displays the predicted sentiment
       and model confidence.

    This is an inference demo. Fine-tuning and evaluation
    are provided in notebooks/colab_finetuning.ipynb.
    """)
