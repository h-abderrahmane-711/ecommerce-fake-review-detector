import os
import torch

# Base directories
BASE_DIR = r"D:\NLP_Project"
DB_DIR   = os.path.join(BASE_DIR, "w5_models", "distilbert_final")
SVM_PATH = os.path.join(BASE_DIR, "w5_models", "svm_tfidf.joblib")
VEC_PATH = os.path.join(BASE_DIR, "w4_features", "tfidf_vectorizer.joblib")
BATCH_OUT_PATH = os.path.join(BASE_DIR, "batch_predictions.csv")

# Hardware & Tokenization settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SEQ_LENGTH = 128
BATCH_SIZE = 32

# Model labels for UI
LABEL_DISTILBERT = "DistilBERT (Fine-Tuned — 98.50% F1)"
LABEL_SVM        = "Linear SVM (TF-IDF — 94.62% F1)"

# High-frequency fake-review bigrams discovered in Week 3 EDA
FAKE_PHRASES = [
    "particularly considering", "especially given", "despite initial",
    "becomes apparent", "exceeded expectations", "highly recommend",
    "well worth", "great addition", "fits seamlessly", "pleasantly surprised"
]

# Pre-loaded examples for quick testing
SAMPLE_REVIEWS = [
    ["This stroller exceeded expectations, particularly considering the affordable price point. Its compact design fits seamlessly into our trunk and the durability becomes apparent immediately."],
    ["Bought this for my 2 year old son. The front wheel squeaks a bit on gravel and the basket underneath is smaller than I hoped, but it folds easily with one hand."],
    ["I was pleasantly surprised by the quality of this blender, especially given how quiet the motor is. Well worth the money and a great addition to any kitchen!"],
    ["Arrived two days late with a cracked lid. Customer service sent a replacement cap within a week, works fine now."]
]