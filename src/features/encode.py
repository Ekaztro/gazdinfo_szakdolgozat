import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = BASE_DIR / "data" / "processed" / "cleaned_products.csv"
output_path = BASE_DIR / "data" / "encoded" / "encoded_products.csv"

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

# -------------------------
# Target változó
# -------------------------

# Ezt fogjuk prediktálni
target = "market_price"

# -------------------------
# Subtypes encoding
# -------------------------

df["subtypes"] = df["subtypes"].fillna("Unknown")

df["subtypes"] = df["subtypes"].apply(
    lambda x: [s.strip() for s in str(x).split(",") if s.strip() != ""]
)

mlb = MultiLabelBinarizer()

subtype_encoded = pd.DataFrame(
    mlb.fit_transform(df["subtypes"]),
    columns=mlb.classes_,
    index=df.index
)

df = pd.concat([df, subtype_encoded], axis=1)

# -------------------------
# Ability encoding (TF-IDF)
# -------------------------

df["ability"] = df["ability"].fillna("").astype(str)

tfidf = TfidfVectorizer(
    max_features=200,   # kontroll alatt tartja a feature számot
    stop_words="english"
)

ability_matrix = tfidf.fit_transform(df["ability"])

ability_df = pd.DataFrame(
    ability_matrix.toarray(),
    columns=tfidf.get_feature_names_out(),
    index=df.index
)

df = pd.concat([df, ability_df], axis=1)

# -------------------------
# Eldobjuk a nem használt oszlopokat
# -------------------------

drop_columns = [
    "name",
    "ability",
    "set_name",
    "subtypes"
]

df = df.drop(columns=drop_columns)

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