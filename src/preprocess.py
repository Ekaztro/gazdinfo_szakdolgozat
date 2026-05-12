import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

# -------------------------
# Projekt root mappa
# -------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

# -------------------------
# Fájlok
# -------------------------

input_path = BASE_DIR / "data" / "products_4_30.csv"
output_path = BASE_DIR / "data" / "cleaned_products.csv"

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

# -------------------------
# HTML tagek eltávolítása
# -------------------------

def clean_html(text):
    if pd.isna(text):
        return ""

    return BeautifulSoup(text, "lxml").get_text(" ", strip=True)

df["ability"] = df["ability"].apply(clean_html)

# -------------------------
# Hiányzó numerikus értékek
# -------------------------

numeric_cols = ["cost", "power", "life"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# NaN → 0
df[numeric_cols] = df[numeric_cols].fillna(0)

# -------------------------
# Hiányzó szöveges értékek
# -------------------------

text_cols = ["type", "color", "subtypes", "rarity", "set_name"]

for col in text_cols:
    df[col] = df[col].fillna("Unknown")

# -------------------------
# NULL market price eltávolítása
# -------------------------

df = df.dropna(subset=["market_price"])
df["market_price"] = pd.to_numeric(
    df["market_price"],
    errors="coerce"
)
df = df[df["market_price"] > 0]

# -------------------------
# whitespace tisztitás
# -------------------------

df["name"] = df["name"].str.strip()

# -------------------------
# Duplikációk törlése
# -------------------------

df = df.drop_duplicates()

# -------------------------
# 1000-nél többet érő lapok kidobása
# -------------------------

df = df[df["market_price"] <= 200]

# -------------------------
# Új CSV mentése
# -------------------------

df.to_csv(output_path, index=False)

print("Tisztítás kész.")
print(df.head())