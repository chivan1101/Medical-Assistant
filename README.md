# Medical Assistant

A small Streamlit demo for finding general health information from MedlinePlus. It includes a few sourced topic summaries and lets visitors search MedlinePlus directly. It does not diagnose conditions or provide personalized medical advice, and it does not require API keys.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Choose **Create app** and select `chivan1101/Medical-Assistant` on the `main` branch.
3. Set the app file path to `app.py`, then deploy.

The app requires no secrets. For severe or emergency symptoms, contact local emergency services; this demo is not a substitute for professional care.
