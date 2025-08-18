# app_tk.py
"""
Modern Tkinter GUI for House Price Prediction
Requires:
  - house_price_model.pkl
  - label_encoders.pkl
  - model_features.pkl
  - house_data.csv
Install:
  pip install pandas numpy scikit-learn matplotlib seaborn ttkbootstrap pillow
Run:
  python app_tk.py
"""

import os
import pickle
from datetime import datetime
import threading
import traceback

import pandas as pd
import numpy as np

import ttkbootstrap as tb
from ttkbootstrap.constants import *
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- config / filenames ---
DATA_CSV = "house_data.csv"
MODEL_PKL = "house_price_model.pkl"
ENCODERS_PKL = "label_encoders.pkl"
FEATURES_PKL = "model_features.pkl"
TRAIN_SCRIPT = "model.py"

# --- helper loaders ---
def safe_load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Failed loading {path}: {e}")
        return None

def load_all():
    model = safe_load_pickle(MODEL_PKL)
    encoders = safe_load_pickle(ENCODERS_PKL)
    features = safe_load_pickle(FEATURES_PKL)
    df = None
    if os.path.exists(DATA_CSV):
        try:
            df = pd.read_csv(DATA_CSV)
        except Exception as e:
            print("Failed to load CSV:", e)
            df = None
    return model, encoders, features, df

# --- main app class ---
class HousePriceApp:
    def __init__(self, root):
        self.root = root
        root.title("🏡 House Price Predictor")
        root.geometry("820x560")
        root.iconify()
        root.after(10, root.deiconify)  # to avoid some iconify issues on certain OS

        # Load resources
        self.model, self.encoders, self.features, self.df = load_all()

        # Top frame (branding)
        header = tb.Frame(root, padding=(12, 12))
        header.pack(fill=X)

        try:
            # if you want to use a small built-in icon, create one; else skip
            logo_path = "logo_small.png"
            if os.path.exists(logo_path):
                img = Image.open(logo_path).resize((48, 48))
                self.logo_img = ImageTk.PhotoImage(img)
                tb.Label(header, image=self.logo_img).pack(side=LEFT, padx=(0,10))
            else:
                tb.Label(header, text="🏡", font=("Helvetica", 26)).pack(side=LEFT, padx=(0,10))
        except Exception:
            tb.Label(header, text="🏡", font=("Helvetica", 26)).pack(side=LEFT, padx=(0,10))

        tb.Label(header, text="House Price Predictor", font=("Helvetica", 20, "bold")).pack(side=LEFT)
        tb.Label(header, text="— Simple, modern UI", font=("Helvetica", 10), foreground="gray").pack(side=LEFT, padx=(8,0))

        # Body frame
        body = tb.Frame(root, padding=(10,10))
        body.pack(fill=BOTH, expand=YES)

        # Left: inputs
        left = tb.Frame(body)
        left.pack(side=LEFT, fill=Y, padx=(0,10), pady=4)

        # House details card
        details_card = tb.LabelFrame(left, text="House Details", padding=12)
        details_card.pack(fill=X, pady=(0,10))

        self.grliv_var = tb.IntVar(value=1500)
        tb.Label(details_card, text="Area (sq ft)").grid(row=0, column=0, sticky=W, pady=6)
        tb.Entry(details_card, textvariable=self.grliv_var, width=12).grid(row=0, column=1, sticky=E, padx=8)

        self.bed_var = tb.IntVar(value=3)
        tb.Label(details_card, text="Bedrooms").grid(row=1, column=0, sticky=W, pady=6)
        tb.Entry(details_card, textvariable=self.bed_var, width=12).grid(row=1, column=1, sticky=E, padx=8)

        self.bath_var = tb.IntVar(value=2)
        tb.Label(details_card, text="Full Bathrooms").grid(row=2, column=0, sticky=W, pady=6)
        tb.Entry(details_card, textvariable=self.bath_var, width=12).grid(row=2, column=1, sticky=E, padx=8)

        self.garage_var = tb.IntVar(value=2)
        tb.Label(details_card, text="Garage (cars)").grid(row=3, column=0, sticky=W, pady=6)
        tb.Entry(details_card, textvariable=self.garage_var, width=12).grid(row=3, column=1, sticky=E, padx=8)

        self.lot_var = tb.IntVar(value=5000)
        tb.Label(details_card, text="Lot Size (sq ft)").grid(row=4, column=0, sticky=W, pady=6)
        tb.Entry(details_card, textvariable=self.lot_var, width=12).grid(row=4, column=1, sticky=E, padx=8)

        # Location card
        loc_card = tb.LabelFrame(left, text="Location & Age", padding=12)
        loc_card.pack(fill=X, pady=(0,10))

        # Neighborhood combobox (populate from CSV if available)
        nb_values = ["Unknown"]
        if self.df is not None and "Neighborhood" in self.df.columns:
            nb_values = sorted(self.df["Neighborhood"].dropna().unique().tolist())
        self.nb_var = tb.StringVar(value=nb_values[0])
        tb.Label(loc_card, text="Neighborhood").grid(row=0, column=0, sticky=W, pady=6)
        tb.Combobox(loc_card, values=nb_values, textvariable=self.nb_var, width=20, bootstyle="info").grid(row=0, column=1, sticky=E, padx=8)

        self.year_var = tb.IntVar(value=2000)
        tb.Label(loc_card, text="Year Built").grid(row=1, column=0, sticky=W, pady=6)
        tb.Entry(loc_card, textvariable=self.year_var, width=12).grid(row=1, column=1, sticky=E, padx=8)

        # Buttons
        btn_frame = tb.Frame(left)
        btn_frame.pack(fill=X, pady=(6,0))
        self.predict_btn = tb.Button(btn_frame, text=" Predict ", bootstyle="success", command=self.on_predict)
        self.predict_btn.pack(side=LEFT, padx=(0,6))
        tb.Button(btn_frame, text=" Clear ", bootstyle="danger", command=self.on_clear).pack(side=LEFT, padx=(0,6))
        tb.Button(btn_frame, text="Show Distribution", bootstyle="secondary", command=self.show_distribution).pack(side=LEFT, padx=(0,6))

        # Right: result + details
        right = tb.Frame(body)
        right.pack(side=LEFT, fill=BOTH, expand=YES, padx=(10,0))

        self.result_card = tb.LabelFrame(right, text="Prediction", padding=16)
        self.result_card.pack(fill=X, pady=(0,10))

        self.result_label = tb.Label(self.result_card, text="No prediction yet", font=("Helvetica", 18), anchor="center")
        self.result_label.pack(fill=X, pady=(6,6))

        self.info_text = tb.Label(self.result_card, text="Enter values on the left and click Predict.", wraplength=380, foreground="gray")
        self.info_text.pack(fill=X)

        # Model diagnostics card
        diag_card = tb.LabelFrame(right, text="Model Diagnostics", padding=12)
        diag_card.pack(fill=BOTH, expand=YES)

        self.diag_text = tb.Text(diag_card, height=10, wrap="word", state="disabled")
        self.diag_text.pack(fill=BOTH, expand=YES)

        # If model missing, show message
        if self.model is None or self.encoders is None or self.features is None:
            self.set_diag("Model files not found. Please run model.py to create:\n - house_price_model.pkl\n - label_encoders.pkl\n - model_features.pkl\nThen restart this app.\n\nIf you placed files recently, restart the app.")
            self.predict_btn.configure(state=DISABLED)

    # utility to write diagnostics
    def set_diag(self, msg):
        self.diag_text.configure(state="normal")
        self.diag_text.delete("1.0", "end")
        self.diag_text.insert("1.0", msg)
        self.diag_text.configure(state="disabled")

    # clear inputs / outputs
    def on_clear(self):
        self.grliv_var.set(1500)
        self.bed_var.set(3)
        self.bath_var.set(2)
        self.garage_var.set(2)
        self.lot_var.set(5000)
        if self.df is not None and "Neighborhood" in self.df.columns:
            self.nb_var.set(sorted(self.df["Neighborhood"].dropna().unique().tolist())[0])
        else:
            self.nb_var.set("Unknown")
        self.year_var.set(2000)
        self.result_label.configure(text="No prediction yet", foreground="black", font=("Helvetica", 18))
        self.info_text.configure(text="Enter values on the left and click Predict.")
        self.set_diag("")

    # prediction logic (runs in thread to avoid blocking UI)
    def on_predict(self):
        if self.model is None:
            tb.show_info("No model", "Model not loaded. Run model.py first.")
            return

        # disable button & show spinner-like feedback
        self.predict_btn.configure(state=DISABLED, text=" Predicting...")

        def _work():
            try:
                # collect inputs
                GrLivArea = int(self.grliv_var.get())
                BedroomAbvGr = int(self.bed_var.get())
                FullBath = int(self.bath_var.get())
                GarageCars = int(self.garage_var.get())
                LotArea = int(self.lot_var.get())
                Neighborhood = str(self.nb_var.get())
                YearBuilt = int(self.year_var.get())
                HouseAge = datetime.now().year - YearBuilt

                input_df = pd.DataFrame([{
                    "GrLivArea": GrLivArea,
                    "BedroomAbvGr": BedroomAbvGr,
                    "FullBath": FullBath,
                    "Neighborhood": Neighborhood,
                    "GarageCars": GarageCars,
                    "LotArea": LotArea,
                    "HouseAge": HouseAge
                }])

                # encode categorical fields using saved encoders
                for col, le in (self.encoders.items() if self.encoders else []):
                    if col in input_df.columns:
                        try:
                            input_df[col] = le.transform(input_df[col].astype(str))
                        except Exception:
                            # if unknown category, try to add it as -1 or nearest
                            input_df[col] = -1

                # ensure correct column order
                feature_list = self.features
                for c in feature_list:
                    if c not in input_df.columns:
                        input_df[c] = 0
                input_df = input_df[feature_list]

                pred = float(self.model.predict(input_df)[0])

                # formatting currency (Indian style thousands separator)
                pred_text = f"₹ {pred:,.0f}"

                # update UI on main thread
                self.root.after(0, lambda: self.show_prediction(pred_text, pred, input_df))
            except Exception as e:
                tb.show_error("Prediction error", f"Prediction failed:\n{e}\n\n{traceback.format_exc()}")
                self.root.after(0, lambda: self.predict_btn.configure(state=NORMAL, text=" Predict "))
        threading.Thread(target=_work, daemon=True).start()

    def show_prediction(self, text, numeric_val, input_df):
        # show result with small animation: "pop" font size
        self.result_label.configure(text=text, foreground="#0b6623", font=("Helvetica", 8))
        self.info_text.configure(text=f"Based on inputs: Area {int(input_df['GrLivArea'])} sq ft, Bedrooms {int(input_df['BedroomAbvGr'])}, Neighborhood {self.nb_var.get()}")

        def animate(step=1):
            size = 8 + step * 2
            self.result_label.configure(font=("Helvetica", size, "bold"))
            if step < 5:
                self.root.after(40, lambda: animate(step+1))
            else:
                # settle to final size
                self.result_label.configure(font=("Helvetica", 20, "bold"))
                self.predict_btn.configure(state=NORMAL, text=" Predict ")
                # append diagnostics text
                diag_msg = f"Predicted sale price: {numeric_val:,.0f}\n"
                if self.df is not None and "SalePrice" in self.df.columns:
                    hist_mean = self.df["SalePrice"].mean()
                    hist_std = self.df["SalePrice"].std()
                    diag_msg += f"Data mean price: {hist_mean:,.0f}  (std: {hist_std:,.0f})\n"
                self.set_diag(diag_msg)

        animate()

    def show_distribution(self):
        if self.df is None or "SalePrice" not in self.df.columns:
            tb.show_info("No data", "house_data.csv is missing or does not contain SalePrice.")
            return

        # build recent prediction for marker if available
        try:
            last_text = self.result_label.cget("text")
            marker = None
            if last_text and last_text.startswith("₹"):
                marker = float(last_text.replace("₹","").replace(",",""))
        except Exception:
            marker = None

        win = tb.Toplevel(self.root)
        win.title("Price Distribution")
        fig, ax = plt.subplots(figsize=(6,4))
        sns.histplot(self.df["SalePrice"], bins=40, ax=ax)
        ax.set_xlabel("SalePrice")
        if marker:
            ax.axvline(marker, color="red", linestyle="--", label="Prediction")
            ax.legend()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=YES)

# --- run app ---
if __name__ == "__main__":
    root = tb.Window(themename="flatly")  # modern theme; change if you like
    # load model files once to pass to the app class
    model, encoders, features, df = load_all()
    app = HousePriceApp(root)
    # inject loaded objects into instance so that methods can access them
    app.model = model
    app.encoders = encoders
    app.features = features
    app.df = df
    root.mainloop()
