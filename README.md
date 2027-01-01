# Sentiment Intelligence

A cloud-ready NLP portfolio project for binary sentiment analysis using a pretrained DistilBERT transformer. It includes:
- A Streamlit inference application.
- A Google Colab fine-tuning notebook using the IMDb dataset.
- Evaluation with accuracy, precision, recall and F1.
- A configurable Hugging Face model ID.
- Deployment instructions for Streamlit Community Cloud.

## 1. Run the app locally

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/sentiment-intelligence.git
cd sentiment-intelligence

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

The first run downloads the default pretrained model. The app runs on CPU and can take some time to start.

## 2. Train your own model in Google Colab

1. Open `notebooks/colab_finetuning.ipynb` in Google Colab.
2. In Colab, select **Runtime → Change runtime type → T4 GPU**, if available.
3. Run the notebook cells in order.
4. The notebook fine-tunes DistilBERT on the IMDb dataset and evaluates it.
5. At the end, log in to Hugging Face (optional) and push your model to your own model repository.
6. Copy the Hugging Face model ID, for example `your-username/sentiment-distilbert-imdb`.

For a private Hugging Face model, configure an access token as a secret in your deployment platform. Never commit tokens to GitHub.

## 3. Use your fine-tuned model

Set the environment variable `SENTIMENT_MODEL` to your Hugging Face model ID.

For local Linux:

```bash
export SENTIMENT_MODEL="your-username/sentiment-distilbert-imdb"
streamlit run app.py
```

For Streamlit Community Cloud:
- Create a new app from this GitHub repository.
- Set the main file path to `app.py`.
- Add `SENTIMENT_MODEL` under **App settings → Secrets** only if you need to override the default model. For a public model, a normal environment variable or Streamlit secret can be used.

## 4. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Visit https://share.streamlit.io/
3. Sign in with GitHub and select **Create app**.
4. Select this repository, branch `main`, and `app.py`.
5. Deploy.

Cloud resource limits can vary. If the full PyTorch model exceeds the app's memory budget, use a hosted inference endpoint or a smaller model rather than trying to load several models at once.

## 5. Project structure

```text
sentiment-intelligence/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── .gitignore
├── runtime.txt
└── notebooks/
    └── colab_finetuning.ipynb
```

## 6. Important technical notes

- The included default model is binary: positive or negative. It does not produce a neutral class.
- The displayed score is the model's confidence-like output, not a calibrated probability or a guarantee.
- Do not compare models using different train/test splits. Keep a fixed test set.
- Avoid data leakage: split the dataset before fitting preprocessing or training.
- Report accuracy and macro-F1, plus inference latency and model size.
- This is a starting portfolio project. Add aspect-based sentiment, cross-domain evaluation and uncertainty handling as documented extensions.

## 7. Suggested next improvements

1. Compare TF-IDF + Logistic Regression and Linear SVM against DistilBERT.
2. Test cross-domain generalisation (train on IMDb, test on a separate review domain).
3. Add aspect-based sentiment analysis.
4. Add unit tests and a CI workflow.
5. Record reproducible results and hardware details in `reports/`.
