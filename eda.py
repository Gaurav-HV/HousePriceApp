# eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ========== 1. Load Dataset ==========
try:
    df = pd.read_csv("house_data.csv")
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ house_data.csv not found! Please place it in the same folder as eda.py")
    exit()

# ========== 2. Create output folder ==========
os.makedirs("eda_outputs", exist_ok=True)

# ========== 3. Basic Info ==========
print("\n📊 Dataset Info:")
print(df.info())

print("\n🔍 Missing Values:")
print(df.isnull().sum())

print("\n📈 Summary Statistics:")
print(df.describe(include="all"))

# ========== 4. Correlation Heatmap ==========
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_outputs/correlation_heatmap.png")
plt.close()

# ========== 5. Distribution of Target ==========
if "SalePrice" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["SalePrice"], kde=True, bins=30)
    plt.title("Distribution of SalePrice")
    plt.xlabel("SalePrice")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("eda_outputs/saleprice_distribution.png")
    plt.close()

# ========== 6. Scatter Plots for Important Features ==========
important_features = ["GrLivArea", "LotArea", "BedroomAbvGr", "FullBath", "GarageCars"]

for feature in important_features:
    if feature in df.columns and "SalePrice" in df.columns:
        plt.figure(figsize=(7, 5))
        sns.scatterplot(x=df[feature], y=df["SalePrice"])
        plt.title(f"{feature} vs SalePrice")
        plt.xlabel(feature)
        plt.ylabel("SalePrice")
        plt.tight_layout()
        plt.savefig(f"eda_outputs/{feature}_vs_saleprice.png")
        plt.close()

# ========== 7. Boxplot for Neighborhood vs Price ==========
if "Neighborhood" in df.columns and "SalePrice" in df.columns:
    plt.figure(figsize=(14, 6))
    sns.boxplot(x="Neighborhood", y="SalePrice", data=df)
    plt.xticks(rotation=90)
    plt.title("Neighborhood vs SalePrice")
    plt.tight_layout()
    plt.savefig("eda_outputs/neighborhood_vs_saleprice.png")
    plt.close()

print("\n✅ EDA completed! Plots saved inside 'eda_outputs/' folder.")
