import pandas as pd
from pathlib import Path

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "cleaned_products.csv"
output_path = BASE_DIR / "data" / "encoded_products.csv"

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

# -------------------------
# Name feature engineering
# -------------------------

df["is_winner"] = df["name"].str.contains(
    "Winner",
    case=False,
    na=False
).astype(int)

df["is_finalist"] = df["name"].str.contains(
    "Finalist",
    case=False,
    na=False
).astype(int)

df["is_promo"] = df["name"].str.contains(
    "Promo",
    case=False,
    na=False
).astype(int)

df["is_manga"] = df["name"].str.contains(
    "Manga",
    case=False,
    na=False
).astype(int)

df["is_alt_art"] = df["name"].str.contains(
    "Alternate|Alt Art|Parallel",
    case=False,
    na=False
).astype(int)

# -------------------------
# Target változó
# -------------------------

# Ezt fogjuk prediktálni
target = "market_price"

# -------------------------
# Eldobjuk a nem használt oszlopokat
# -------------------------

drop_columns = [

    "ability",
    "set_name",
    "subtypes"
]

df = df.drop(columns=drop_columns)

df = df.drop(columns=["name"])

# -------------------------
# Kategorikus oszlopok
# -------------------------

categorical_cols = [
    "type",
    "color",
    "rarity"
]

# -------------------------
# One-hot encoding
# -------------------------

df_encoded = pd.get_dummies(
    df,
    columns=categorical_cols
)

# -------------------------
# Boolean -> int
# -------------------------

df_encoded = df_encoded.astype(int, errors="ignore")

# -------------------------
# Mentés
# -------------------------

df_encoded.to_csv(output_path, index=False)

print("Encoding kész.")
print(df_encoded.head())

print("\nShape:")
print(df_encoded.shape)