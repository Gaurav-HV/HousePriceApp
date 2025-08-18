import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import subprocess
from datetime import datetime
import matplotlib.pyplot as plt

st.set_page_config(page_title="🏠 House Price Predictor", layout="centered", initial_sidebar_state="expanded")

# --- UI theming (dark but high-contrast) ---
st.markdown(
    """
    <style>
    .main {background-color: #0b0f14; color: #ffffff;}
    .stApp { background-color: #0b0f14; }
    .block-container { padding-top: 1rem; }
    h1, h2, h3, h4, h5, h6 { color: #ffffff !important; font-weight: 700; }
    .stButton>button {background-color: #00b894; color: white; border-radius: 8px; padding:0.6rem 1rem; font-weight:700; font-size:16px;}
    .stButton>button:hover {background-color: #019874;}
    
    .stMarkdown { color: #d6f0ff; font-size: 16px; }
    label, .stNumberInput label, .stSelectbox label {
        font-size: 15px !important; 
        color: #ffffff !important;
        font-weight: 600;
    }

    /* Predicted price section */
    .pred-label {
        font-size: 22px;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 6px;
        text-align: center;
    }
    .pred-value {
        font-size: 48px;   /* increased from 36px */
        font-weight: 800;
        color: #00e6b8; /* elegant aqua */
        text-align: center;
    }
    .divider {
        margin: 10px auto;
        border-bottom: 1px solid #444;
        width: 60%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏠 House Price Predictor")

# --- file paths ---
DATA_CSV = "house_data.csv"
MODEL_PKL = "house_price_model.pkl"
ENCODERS_PKL = "label_encoders.pkl"
FEATURES_PKL = "model_features.pkl"
TRAIN_SCRIPT = "model.py"

# --- helpers ---
def load_csv(path=DATA_CSV):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

def safe_load_pickle(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None

def retrain_model():
    if not os.path.exists(TRAIN_SCRIPT):
        return False, f"{TRAIN_SCRIPT} not found in folder."
    try:
        proc = subprocess.run(["python", TRAIN_SCRIPT], capture_output=True, text=True, timeout=300)
        out = proc.stdout + "\n" + proc.stderr
        return proc.returncode == 0, out
    except Exception as e:
        return False, str(e)

def encode_value(col, val, encoders):
    le = encoders.get(col)
    if le is None:
        return val
    try:
        v = str(val)
        if v in list(map(str, le.classes_)):
            return int(le.transform([v])[0])
        else:
            return -1
    except Exception:
        return -1

# --- load dataset ---
df = load_csv()
if df is None:
    st.error(f"`{DATA_CSV}` not found in this folder.")
    st.stop()

# determine target column
TARGET = None
for possible in ["SalePrice", "price", "Price"]:
    if possible in df.columns:
        TARGET = possible
        break
if not TARGET:
    st.error("No price column found.")
    st.stop()

# --- load model & metadata ---
model = safe_load_pickle(MODEL_PKL)
encoders = safe_load_pickle(ENCODERS_PKL) or {}
model_features = safe_load_pickle(FEATURES_PKL)

# mapping for user-friendly names
feature_name_map = {
    "GrLivArea": "Above Ground Living Area (sq ft)",
    "BedroomAbvGr": "Number of Bedrooms",
    "FullBath": "Number of Full Bathrooms",
    "Neighborhood": "Neighborhood",
    "GarageCars": "Garage Capacity (Cars)",
    "LotArea": "Lot Area (sq ft)",
    "HouseAge": "Age of the House (years)"
}

# --- Determine UI fields ---
def choose_features():
    if model_features:
        return model_features.copy()
    nums = df.select_dtypes(include=[np.number]).columns.tolist()
    nums = [c for c in nums if c not in ("Id", TARGET)]
    top_nums = nums[:6]
    cats = [c for c in df.select_dtypes(include=["object"]).columns if df[c].nunique() <= 20][:3]
    return top_nums + cats

selected_features = choose_features()

# --- Prediction form ---
st.markdown("### ✍️ Enter values for prediction")
input_vals = {}
cols = st.columns(2)

for i, feat in enumerate(selected_features):
    display_name = feature_name_map.get(feat, feat)
    if feat not in df.columns:
        input_vals[feat] = cols[i % 2].number_input(display_name, value=0)
        continue

    series = df[feat]
    if pd.api.types.is_numeric_dtype(series):
        min_v = float(series.min())
        max_v = float(series.max())
        median_v = float(series.median())
        step = max(1.0, (max_v - min_v) / 100.0)
        input_vals[feat] = cols[i % 2].number_input(display_name, value=round(median_v, 2), min_value=min_v, max_value=max_v, step=step)
    else:
        opts = sorted(list(series.dropna().unique()))
        if len(opts) == 0:
            input_vals[feat] = cols[i % 2].text_input(display_name, value="")
        else:
            input_vals[feat] = cols[i % 2].selectbox(display_name, opts, index=0)

# Special handling: HouseAge
if "HouseAge" in selected_features and "YearBuilt" in df.columns and "HouseAge" not in df.columns:
    year = cols[0].number_input("Year Built (to compute Age of the House)", min_value=1800, max_value=datetime.now().year, value=2000)
    input_vals["HouseAge"] = datetime.now().year - year

# Predict button
if st.button("🔮 Predict Price"):
    if model is None:
        st.error("Model not loaded.")
    else:
        X_row = {}
        for feat in selected_features:
            raw_val = input_vals.get(feat, 0)
            if feat in encoders:
                encoded = encode_value(feat, raw_val, encoders)
                X_row[feat] = encoded
            else:
                X_row[feat] = raw_val

        X_df = pd.DataFrame([X_row])
        expected = model_features if model_features else list(X_df.columns)
        for col in expected:
            if col not in X_df.columns:
                X_df[col] = 0
        X_df = X_df[expected]

        try:
            pred = model.predict(X_df)[0]

            # --- Clean & Elegant Predicted Price ---
            st.markdown('<p class="pred-label">Predicted Sale Price:</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="pred-value">₹ {pred:,.0f}</p>', unsafe_allow_html=True)
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

            # --- Histogram with better readability ---
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df[TARGET], bins=40, color="#00d2ff", alpha=0.7, edgecolor="white", label="Dataset Prices")
            ax.axvline(pred, color="red", linestyle="--", linewidth=2, label="Predicted Price")

            ax.set_title("📊 Comparison with Dataset", fontsize=16, color="white", weight="bold")
            ax.set_xlabel("House Price", fontsize=14, color="white")
            ax.set_ylabel("Frequency", fontsize=14, color="white")
            ax.tick_params(colors="white", labelsize=12)

            legend = ax.legend(facecolor="#222", edgecolor="white", fontsize=12)
            for text in legend.get_texts():
                text.set_color("white")   # force legend text white

            fig.patch.set_facecolor("#0b0f14")
            ax.set_facecolor("#111418")

            st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
