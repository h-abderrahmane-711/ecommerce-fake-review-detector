import os
import gc
import time
import joblib
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)

# ==========================================
# 0. Setup & GPU Check
# ==========================================
assert torch.cuda.is_available(), "No CUDA GPU detected! Check your PyTorch install."
device = torch.device("cuda")
print(f"Running on GPU: {torch.cuda.get_device_name(0)}")

BASE_DIR  = r"D:\NLP_Project"
FEAT_DIR  = os.path.join(BASE_DIR, "w4_features")
MODEL_DIR = os.path.join(BASE_DIR, "w5_models")
PLOT_DIR  = os.path.join(BASE_DIR, "w5_plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# Load splits & features
train_df = pd.read_csv(os.path.join(FEAT_DIR, "train.csv"))
val_df   = pd.read_csv(os.path.join(FEAT_DIR, "val.csv"))
test_df  = pd.read_csv(os.path.join(FEAT_DIR, "test.csv"))

y_train = train_df['label'].values
y_val   = val_df['label'].values
y_test  = test_df['label'].values

X_train_bow   = sp.load_npz(os.path.join(FEAT_DIR, "X_train_bow.npz"))
X_val_bow     = sp.load_npz(os.path.join(FEAT_DIR, "X_val_bow.npz"))
X_test_bow    = sp.load_npz(os.path.join(FEAT_DIR, "X_test_bow.npz"))

X_train_tfidf = sp.load_npz(os.path.join(FEAT_DIR, "X_train_tfidf.npz"))
X_val_tfidf   = sp.load_npz(os.path.join(FEAT_DIR, "X_val_tfidf.npz"))
X_test_tfidf  = sp.load_npz(os.path.join(FEAT_DIR, "X_test_tfidf.npz"))

X_train_bert  = np.load(os.path.join(FEAT_DIR, "X_train_bert.npy"))
X_val_bert    = np.load(os.path.join(FEAT_DIR, "X_val_bert.npy"))
X_test_bert   = np.load(os.path.join(FEAT_DIR, "X_test_bert.npy"))

results, test_preds, test_probs = [], {}, {}

def evaluate_model(name, y_true, y_pred, y_prob, train_time):
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Train Time (s)": round(train_time, 2)
    }
    results.append(row)
    test_preds[name] = y_pred
    test_probs[name] = y_prob
    print(
        f"{name:25s} | Acc: {row['Accuracy']:.4f} | Prec: {row['Precision']:.4f} | "
        f"Rec: {row['Recall']:.4f} | F1: {row['F1-Score']:.4f} | "
        f"AUC: {row['ROC-AUC']:.4f} | Time: {row['Train Time (s)']}s"
    )

# ==========================================
# 1. Multinomial Naive Bayes (BoW)
# ==========================================
print("\n[1/5] Training Naive Bayes (BoW)...")
best_alpha, best_f1 = 1.0, 0.0
for alpha in [0.1, 0.5, 1.0, 2.0]:
    m = MultinomialNB(alpha=alpha).fit(X_train_bow, y_train)
    f1 = f1_score(y_val, m.predict(X_val_bow))
    if f1 > best_f1:
        best_f1, best_alpha = f1, alpha

t0 = time.time()
nb_model = MultinomialNB(alpha=best_alpha).fit(X_train_bow, y_train)
nb_time = time.time() - t0
print(f"Best NB alpha={best_alpha} (Val F1={best_f1:.4f})")
evaluate_model(
    "Naive Bayes (BoW)", y_test,
    nb_model.predict(X_test_bow), nb_model.predict_proba(X_test_bow)[:, 1], nb_time
)
joblib.dump(nb_model, os.path.join(MODEL_DIR, "nb_bow.joblib"))

# ==========================================
# 2. Linear SVM (TF-IDF)
# ==========================================
print("\n[2/5] Training Linear SVM (TF-IDF)...")
best_c, best_f1 = 1.0, 0.0
for c in [0.1, 0.5, 1.0, 2.0]:
    m = LinearSVC(C=c, class_weight='balanced', random_state=42).fit(X_train_tfidf, y_train)
    f1 = f1_score(y_val, m.predict(X_val_tfidf))
    if f1 > best_f1:
        best_f1, best_c = f1, c

t0 = time.time()
base_svm = LinearSVC(C=best_c, class_weight='balanced', random_state=42)
svm_model = CalibratedClassifierCV(base_svm, cv=3).fit(X_train_tfidf, y_train)
svm_time = time.time() - t0
print(f"Best SVM C={best_c} (Val F1={best_f1:.4f})")
evaluate_model(
    "Linear SVM (TF-IDF)", y_test,
    svm_model.predict(X_test_tfidf), svm_model.predict_proba(X_test_tfidf)[:, 1], svm_time
)
joblib.dump(svm_model, os.path.join(MODEL_DIR, "svm_tfidf.joblib"))

# ==========================================
# 3. Logistic Regression (MiniLM Embeddings)
# ==========================================
print("\n[3/5] Training Logistic Regression (MiniLM Embeddings)...")
best_c, best_f1 = 1.0, 0.0
for c in [0.1, 1.0, 5.0]:
    m = LogisticRegression(C=c, max_iter=1000, class_weight='balanced', random_state=42).fit(X_train_bert, y_train)
    f1 = f1_score(y_val, m.predict(X_val_bert))
    if f1 > best_f1:
        best_f1, best_c = f1, c

t0 = time.time()
lr_bert = LogisticRegression(C=best_c, max_iter=1000, class_weight='balanced', random_state=42).fit(X_train_bert, y_train)
lr_time = time.time() - t0
print(f"Best LR (BERT) C={best_c} (Val F1={best_f1:.4f})")
evaluate_model(
    "LogReg (MiniLM Emb.)", y_test,
    lr_bert.predict(X_test_bert), lr_bert.predict_proba(X_test_bert)[:, 1], lr_time
)
joblib.dump(lr_bert, os.path.join(MODEL_DIR, "logreg_minilm.joblib"))

# ==========================================
# 4. BiLSTM (PyTorch on RTX 3050)
# ==========================================
print("\n[4/5] Training BiLSTM (PyTorch GPU)...")
torch.manual_seed(42)
MAX_VOCAB, MAX_LEN = 15000, 150

word_counts = Counter()
for text in train_df['cleaned_text'].astype(str):
    word_counts.update(text.split())
vocab = {w: i + 2 for i, (w, _) in enumerate(word_counts.most_common(MAX_VOCAB - 2))}
# 0 = PAD, 1 = UNK

def encode_texts(texts):
    arr = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, text in enumerate(texts):
        for j, tok in enumerate(str(text).split()[:MAX_LEN]):
            arr[i, j] = vocab.get(tok, 1)
    return arr

X_tr_seq = torch.tensor(encode_texts(train_df['cleaned_text']), dtype=torch.long)
X_va_seq = torch.tensor(encode_texts(val_df['cleaned_text']), dtype=torch.long)
X_te_seq = torch.tensor(encode_texts(test_df['cleaned_text']), dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_tr_seq, torch.tensor(y_train, dtype=torch.float32)), batch_size=128, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_va_seq, torch.tensor(y_val, dtype=torch.float32)), batch_size=256)
test_loader  = DataLoader(TensorDataset(X_te_seq), batch_size=256)

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(self.embedding(x))
        h = torch.cat((h_n[-2], h_n[-1]), dim=1)
        h = self.dropout(self.relu(self.fc1(self.dropout(h))))
        return self.fc2(h).squeeze(1)

bilstm = BiLSTMClassifier(MAX_VOCAB).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(bilstm.parameters(), lr=1e-3)

best_val_loss, patience_counter, best_state = float('inf'), 0, None
t0 = time.time()
for epoch in range(8):
    bilstm.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(bilstm(xb), yb)
        loss.backward()
        optimizer.step()

    bilstm.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(bilstm(xb), yb).item() * len(yb)
    val_loss /= len(y_val)
    print(f"  BiLSTM Epoch {epoch+1}/8 - val_loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.cpu().clone() for k, v in bilstm.state_dict().items()}
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= 2:
            print("  Early stopping triggered.")
            break

bilstm_time = time.time() - t0
bilstm.load_state_dict(best_state)
bilstm.eval()

probs_list = []
with torch.no_grad():
    for (xb,) in test_loader:
        probs_list.append(torch.sigmoid(bilstm(xb.to(device))).cpu().numpy())

bilstm_probs = np.concatenate(probs_list)
bilstm_preds = (bilstm_probs >= 0.5).astype(int)
evaluate_model("BiLSTM (PyTorch)", y_test, bilstm_preds, bilstm_probs, bilstm_time)
torch.save(bilstm.state_dict(), os.path.join(MODEL_DIR, "bilstm_model.pt"))

# Free VRAM before DistilBERT
del bilstm, X_tr_seq, X_va_seq, X_te_seq, train_loader, val_loader, test_loader
gc.collect()
torch.cuda.empty_cache()

# ==========================================
# 5. DistilBERT Fine-Tuning (4GB VRAM Safe)
# ==========================================
print("\n[5/5] Fine-Tuning DistilBERT (4GB VRAM config)...")
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_batch(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

ds_train = Dataset.from_pandas(train_df[['text', 'label']]).map(tokenize_batch, batched=True)
ds_val   = Dataset.from_pandas(val_df[['text', 'label']]).map(tokenize_batch, batched=True)
ds_test  = Dataset.from_pandas(test_df[['text', 'label']]).map(tokenize_batch, batched=True)

for ds in [ds_train, ds_val, ds_test]:
    ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "f1": f1_score(labels, preds)}

distilbert = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir=os.path.join(MODEL_DIR, "distilbert_ckpt"),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,      # Safe for 4GB VRAM
    gradient_accumulation_steps=4,      # Effective batch size = 32
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    fp16=True,
    gradient_checkpointing=True,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=200,
    report_to="none"
)

trainer = Trainer(
    model=distilbert,
    args=training_args,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    compute_metrics=compute_metrics
)

t0 = time.time()
trainer.train()
db_time = time.time() - t0

pred_out = trainer.predict(ds_test)
logits = pred_out.predictions
probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
preds = np.argmax(logits, axis=-1)

evaluate_model("DistilBERT (Fine-tuned)", y_test, preds, probs, db_time)
trainer.save_model(os.path.join(MODEL_DIR, "distilbert_final"))
tokenizer.save_pretrained(os.path.join(MODEL_DIR, "distilbert_final"))

# ==========================================
# 6. Save Benchmark Table & Plots
# ==========================================
results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True)
print("\n=== FINAL TEST SET BENCHMARK ===")
print(results_df.to_string(index=False))
results_df.to_csv(os.path.join(MODEL_DIR, "benchmark_results.csv"), index=False)

sns.set_theme(style="whitegrid")

# 1. Metric Comparison Bar Chart
melted = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
    var_name="Metric",
    value_name="Score"
)
plt.figure(figsize=(11, 5))
sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
plt.ylim(0.70, 1.02)
plt.title("Test Set Performance Comparison Across NLP Models")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "model_comparison.png"), dpi=200)
plt.close()

# 2. Confusion Matrices
fig, axes = plt.subplots(1, len(results_df), figsize=(18, 3.5))
for ax, model_name in zip(axes, results_df["Model"]):
    cm = confusion_matrix(y_test, test_preds[model_name])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"]
    )
    ax.set_title(model_name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "confusion_matrices.png"), dpi=200)
plt.close()

# 3. ROC Curves
plt.figure(figsize=(8, 6))
for model_name in results_df["Model"]:
    fpr, tpr, _ = roc_curve(y_test, test_probs[model_name])
    auc_val = results_df.loc[results_df["Model"] == model_name, "ROC-AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_val:.4f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Fake Review Detection (Test Set)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "roc_curves.png"), dpi=200)
plt.close()

print(f"\nAll models saved to: {MODEL_DIR}")
print(f"All plots saved to:  {PLOT_DIR}")