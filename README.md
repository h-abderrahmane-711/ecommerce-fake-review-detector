# E-Commerce Fake Review Detector

End-to-end NLP pipeline and modular **Gradio** web application for detecting synthetic and deceptive e-commerce product reviews.

## Project Architecture
- w4_features/ & w5_models/ — TF-IDF vectorizers, Linear SVM baseline, and fine-tuned **DistilBERT** transformer artifacts.
- pp/ — Modular inference & UI package (config.py, nalyzer.py, predictor.py, ui.py).
- un_app.py — Application entry point launching the interactive single-review inspector and batch CSV scorer.
- sample_reviews.csv — Sample dataset for testing batch scoring.

## Model Performance
- **DistilBERT (Fine-Tuned):** 98.50% Test F1 · 0.9985 ROC-AUC
- **Linear SVM + TF-IDF:** 94.62% Test F1

## Local Setup & Launch
`ash
git lfs pull
pip install -r requirements.txt
python run_app.py
