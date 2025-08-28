
import streamlit as st
import joblib
import pickle
import numpy as np
from pathlib import Path

st.set_page_config(page_title="News Classifier", layout="centered")

@st.cache_resource
def load_artifacts():
    def try_load(path):
        p = Path(path)
        if not p.exists():
            return None
        # try joblib
        try:
            return joblib.load(p)
        except Exception:
            pass
        # try pickle
        try:
            with open(p, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    model = try_load("svm_model.joblib") or try_load("svm_model.pkl")
    vectorizer = try_load("tfidf_vectorizer.joblib") or try_load("tfidf_vectorizer.pkl")
    label_map = try_load("label_map.joblib") or try_load("label_map.pkl") or {}
    return model, vectorizer, label_map

model, vectorizer, label_map = load_artifacts()

st.title("📰 News Classifier")
st.write("Model: SVM (TF-IDF). Paste a news article below and click **Predict**.")

text = st.text_area("Enter news article here", height=200)

if st.button("Predict"):
    if model is None or vectorizer is None:
        st.error("Model or vectorizer not found. Make sure svm_model.joblib and tfidf_vectorizer.joblib are in the repo.")
    elif not text.strip():
        st.warning("Please paste or type a news article.")
    else:
        X = vectorizer.transform([text])
        pred = model.predict(X)[0]

        # If model returns numeric label, convert via label_map
        if isinstance(pred, (int, np.integer)):
            category = label_map.get(int(pred), str(pred))
        else:
            category = str(pred)

        st.success(f"**Predicted category:** {category}")

        # Show confidence if available
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            df = {c: float(p) for c, p in zip(model.classes_, probs)}
            st.write("Class probabilities:")
            st.json(df)
        elif hasattr(model, "decision_function"):
            try:
                scores = model.decision_function(X)
                scores = np.asarray(scores).ravel()
                exp = np.exp(scores - scores.max())
                probs = exp / exp.sum()
                df = {c: float(p) for c, p in zip(model.classes_, probs)}
                st.write("Approximate confidence (from decision function):")
                st.json(df)
            except Exception:
                pass
