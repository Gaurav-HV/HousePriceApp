# model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle
from datetime import datetime

# Target year for age calculation
CURRENT_YEAR = datetime.now().year

# 1. Load Dataset
try:
    df = pd.read_csv("house_data.csv")  # Kaggle train.csv renamed
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ house_data.csv not found! Please place it in the same folder as model.py")
    exit()

# 2. Select only the relevant features
# These match exactly what you'll use in the UI
features = [
    "GrLivArea",       # Area (sq ft)
    "BedroomAbvGr",    # Number of bedrooms
    "FullBath",        # Number of full bathrooms
    "Neighborhood",    # Location
    "YearBuilt",       # Year built (will convert to age)
    "GarageCars",      # Garage size (cars)
    "LotArea"          # Lot size (sq ft)
]

# Keep only selected columns + target
df = df[features + ["SalePrice"]]

# 3. Data Cleaning
df = df.dropna(subset=["SalePrice"])
df.fillna(0, inplace=True)

# 4. Convert YearBuilt → Age
df["HouseAge"] = CURRENT_YEAR - df["YearBuilt"]
df.drop(columns=["YearBuilt"], inplace=True)

# 5. Encode categorical features
label_encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 6. Train/Test split
X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"📊 Mean Squared Error: {mse:.2f}")
print(f"📈 R² Score: {r2:.2f}")

# 9. Save model + encoders + feature list
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

with open("model_features.pkl", "wb") as f:
    pickle.dump(X.columns.tolist(), f)

print("💾 Model, encoders, and features saved successfully!")
