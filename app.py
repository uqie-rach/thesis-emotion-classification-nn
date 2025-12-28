import streamlit as st
import pandas as pd
import numpy as np
import pickle
from gensim.models import Word2Vec
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# ============================================
# LOADERS
# ============================================

@st.cache_resource
def load_model_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_word2vec(path="models/word2vec.model"):
    return Word2Vec.load(path).wv

@st.cache_data
def load_dataset(path="dataset/combined_emotion.csv"):
    return pd.read_csv(path)

def load_label_encoder_fallback():
    df = load_dataset()
    le = LabelEncoder()
    le.fit(df["emotion"])
    return le


# ============================================
# VECTORIZATION
# ============================================

def sentence_to_avg(sentence, wv, dim):
    words = sentence.lower().split()
    vecs = [wv[w] for w in words if w in wv]
    if len(vecs) == 0:
        return np.zeros(dim)
    return np.mean(vecs, axis=0)

def prepare_input(sentences, wv, dim):
    return np.vstack([sentence_to_avg(s, wv, dim) for s in sentences])


# ============================================
# MAIN APP
# ============================================

def main():
    st.set_page_config("Emotion Classification", layout="centered")
    st.title("🔍 Emotion Classification with Neural Network")

    # === Sidebar Model Selector ===
    st.sidebar.title("🧠 Model Selection")
    model_choice = st.sidebar.selectbox(
        "Choose a model",
        ["baseline", "smote", "fs", "smote-fs"]
    )

    model_paths = {
        "baseline":   "models/baseline_h128_lr1e-3.pkl",
        "smote":      "models/smote_h128_lr1e-3.pkl",
        "fs":         "models/fs_h128_lr1e-3.pkl",
        "smote-fs":   "models/smote-fs_h128_lr1e-3.pkl",
    }

    # === Load Selected Model Bundle ===
    bundle = load_model_bundle(model_paths[model_choice])

    model = bundle.get("model")
    selector = bundle.get("selector", None)
    le = bundle.get("label_encoder", None)

    if model is None:
        st.error("❌ Invalid model file.")
        st.stop()

    if le is None:
        st.warning("⚠️ LabelEncoder missing — using fallback.")
        le = load_label_encoder_fallback()

    wv = load_word2vec()
    df = load_dataset()

    # ✔️ DETECT model input dimension (150 or 135)
    model_input_dim = model.W1.shape[1]

    # st.info(f"🔧 Model input dimension detected: **{model_input_dim}**")

    # ============================================
    # Manual Prediction
    # ============================================
    st.subheader("✏️ Manual Prediction")
    sentence_input = st.text_input("Enter a sentence:")

    if st.button("Predict"):
        vec = prepare_input([sentence_input], wv, dim=150)

        # Apply feature selection if needed
        if selector:
            vec = selector.transform(vec)
        else:
            # If model expects smaller dim but no selector — fallback cut
            if vec.shape[1] > model_input_dim:
                vec = vec[:, :model_input_dim]

        # Final reshape: (input_dim, 1)
        vec = vec.T

        pred = model.predict(vec)
        pred_label = le.inverse_transform(pred)

        st.success(f"Predicted emotion: **{pred_label[0]}**")

    # ============================================
    # Random Test
    # ============================================
    st.subheader("🎲 Random Test (10 Samples)")
    if st.button("Run Random Test"):
        sample_df = df.sample(10).reset_index(drop=True)
        sentences = sample_df["sentence"].tolist()
        actual = sample_df["emotion"].tolist()

        vecs = prepare_input(sentences, wv, dim=150)

        # Feature selection
        if selector:
            vecs = selector.transform(vecs)
        else:
            if vecs.shape[1] > model_input_dim:
                vecs = vecs[:, :model_input_dim]

        vecs = vecs.T

        preds = model.predict(vecs)
        pred_labels = le.inverse_transform(preds)

        result_df = pd.DataFrame({
            "Sentence": sentences,
            "Actual": actual,
            "Predicted": pred_labels
        })
        st.dataframe(result_df)

        st.text("📊 Classification Report:")
        report = classification_report(
            result_df["Actual"],
            result_df["Predicted"],
            labels=le.classes_,
            target_names=le.classes_,
            zero_division=0
        )
        st.code(report)


if __name__ == "__main__":
    main()
