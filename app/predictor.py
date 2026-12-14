import os
import re
import time
import joblib
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from app.config import (
    DB_DIR, SVM_PATH, VEC_PATH, BATCH_OUT_PATH,
    DEVICE, MAX_SEQ_LENGTH, BATCH_SIZE,
    LABEL_DISTILBERT, LABEL_SVM
)
from app.analyzer import analyze_linguistic_cues


class FakeReviewDetector:
    def __init__(self):
        print(f"[INFO] Loading DistilBERT on: {DEVICE}")
        self.tokenizer = AutoTokenizer.from_pretrained(DB_DIR)
        self.distilbert = AutoModelForSequenceClassification.from_pretrained(DB_DIR).to(DEVICE)
        self.distilbert.eval()

        self.has_svm = os.path.exists(SVM_PATH) and os.path.exists(VEC_PATH)
        if self.has_svm:
            print("[INFO] Loading Linear SVM & TF-IDF fallback artifacts...")
            self.svm_model = joblib.load(SVM_PATH)
            self.tfidf_vec = joblib.load(VEC_PATH)

    def get_available_models(self) -> list[str]:
        models = [LABEL_DISTILBERT]
        if self.has_svm:
            models.append(LABEL_SVM)
        return models

    def predict_single(self, review_text: str, model_choice: str):
        if not review_text or not review_text.strip():
            return {"Real Review": 0.0, "Fake Review": 0.0}, "Please enter a review first."

        t0 = time.perf_counter()

        if model_choice == LABEL_DISTILBERT or not self.has_svm:
            inputs = self.tokenizer(
                review_text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_SEQ_LENGTH
            ).to(DEVICE)
            with torch.no_grad():
                logits = self.distilbert(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            p_real, p_fake = float(probs[0]), float(probs[1])
            active_model = f"DistilBERT ({DEVICE.type.upper()})"
        else:
            cleaned = re.sub(r"[^a-z\s]", " ", review_text.lower())
            X_vec = self.tfidf_vec.transform([cleaned])
            probs = self.svm_model.predict_proba(X_vec)[0]
            p_real, p_fake = float(probs[0]), float(probs[1])
            active_model = "Linear SVM + TF-IDF (CPU)"

        latency_ms = (time.perf_counter() - t0) * 1000
        verdict = (
            "FAKE (Computer-Generated / Deceptive)"
            if p_fake >= 0.5
            else "REAL (Authentic Customer Review)"
        )

        summary = (
            f"### Verdict: {verdict}\n"
            f"- **Active Model:** {active_model}\n"
            f"- **Inference Latency:** {latency_ms:.2f} ms\n"
            f"{analyze_linguistic_cues(review_text)}"
        )
        return {"Real Review": p_real, "Fake Review": p_fake}, summary

    def predict_batch_csv(self, file_obj):
        if file_obj is None:
            return None, "Upload a CSV file containing a `text` column."

        import io
        raw_bytes = open(file_obj.name, "rb").read()
        raw_text = None
        for enc in ("utf-8-sig", "utf-16", "utf-8", "latin-1"):
            try:
                raw_text = raw_bytes.decode(enc)
                break
            except Exception:
                continue

        if raw_text is None:
            return None, "Error: Could not decode the uploaded CSV file."

        # If lines were accidentally wrapped in outer quotes (e.g., '"review_id,category,text",'), unwrap them
        lines = raw_text.splitlines()
        if lines and lines[0].lstrip().startswith('"') and "text" in lines[0].lower():
            cleaned_lines = []
            for line in lines:
                s = line.rstrip(",").strip()
                if s.startswith('"') and s.endswith('"') and len(s) >= 2:
                    s = s[1:-1].replace('""', '"')
                cleaned_lines.append(s)
            raw_text = "\n".join(cleaned_lines)

        df = None
        for sep in (",", ";", "\t"):
            try:
                temp_df = pd.read_csv(io.StringIO(raw_text), sep=sep, on_bad_lines="skip")
                cols_lower = [str(c).strip().lower() for c in temp_df.columns]
                if "text" in cols_lower:
                    df = temp_df
                    break
            except Exception:
                continue

        if df is None:
            return None, "Error: Could not find a valid `text` column in the uploaded CSV."

        df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False, na=False)]
        df.columns = [str(c).strip() for c in df.columns]
        lower_map = {c.lower(): c for c in df.columns}

        text_col = lower_map["text"]
        texts = df[text_col].fillna("").astype(str).tolist()
        fake_probs = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_SEQ_LENGTH
            ).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(self.distilbert(**inputs).logits, dim=-1)[:, 1].cpu().numpy()
            fake_probs.extend(probs.tolist())

        df["fake_probability"] = [round(p, 4) for p in fake_probs]
        df["prediction"] = ["Fake" if p >= 0.5 else "Real" for p in fake_probs]
        df.to_csv(BATCH_OUT_PATH, index=False, encoding="utf-8-sig")

        fake_count = sum(1 for p in fake_probs if p >= 0.5)
        pct = (fake_count / len(df)) * 100 if len(df) > 0 else 0
        status = (
            f"Scored **{len(df)}** reviews: "
            f"**{fake_count} Fake** ({pct:.1f}%), "
            f"**{len(df) - fake_count} Real**."
        )
        return BATCH_OUT_PATH, status