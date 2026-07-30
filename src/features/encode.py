import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import ast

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

def clean_subtypes(text):
    if pd.isna(text):
        return []

    values = []

    for s in str(text).split(","):
        s = s.strip()

        if not s:
            continue

        # normalizálás
        if s.upper() == "FILM":
            s = "Film"

        elif s.upper() == "SMILE":
            s = "Smile"

        elif s.upper() == "GERMA 66":
            s = "GERMA 66"

        elif s.upper().startswith("CP"):
            s = s.upper()

        values.append(s)

    return values

df["subtypes"] = df["subtypes"].apply(clean_subtypes)

mlb = MultiLabelBinarizer()

subtype_encoded = pd.DataFrame(
    mlb.fit_transform(df["subtypes"]),
    columns=[
        f"subtype_{x}"
        for x in mlb.classes_
    ],
    index=df.index
)

df = pd.concat([df, subtype_encoded], axis=1)

# -------------------------
# Ability keywords parsing
# -------------------------

def parse_keywords(value):

    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        return ast.literal_eval(value)

    except:
        return []


df["ability_keywords"] = (
    df["ability_keywords"]
    .apply(parse_keywords)
)

# -------------------------
# Remove duplicate ability keywords
# -------------------------

def remove_duplicates(values):

    if not isinstance(values, list):
        return []

    return list(dict.fromkeys(values))


df["ability_keywords"] = df["ability_keywords"].apply(
    remove_duplicates
)

# -------------------------
# Ability keyword extraction
# -------------------------

mlb_keywords = MultiLabelBinarizer()

keyword_encoded = pd.DataFrame(
    mlb_keywords.fit_transform(
        df["ability_keywords"]
    ),
    columns=[
        f"keyword_{x.replace(':','_')}"
        for x in mlb_keywords.classes_
    ],
    index=df.index
)


df = pd.concat(
    [
        df,
        keyword_encoded
    ],
    axis=1
)

# -------------------------
# Ability encoding (TF-IDF)
# -------------------------

#df["ability"] = df["ability"].fillna("").astype(str)

#tfidf = TfidfVectorizer(
#    max_features=200,   # kontroll alatt tartja a feature számot
#    stop_words="english",
#    token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"
#)

#ability_matrix = tfidf.fit_transform(df["ability"])

#ability_df = pd.DataFrame(
#    ability_matrix.toarray(),
#    columns=[
#        f"ability_{x}"
#        for x in tfidf.get_feature_names_out()
#    ],
#    index=df.index
#)

#df = pd.concat([df, ability_df], axis=1)

#print(df.columns[df.columns.duplicated()])
#print(df["type"].head())

# -------------------------
# Eldobjuk a nem használt oszlopokat
# -------------------------

drop_columns = [
    "name",
    "ability",
    "set_name",
    "subtypes",
    "card_key",
    "ability_keywords"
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

bool_cols = df_encoded.select_dtypes(
    include="bool"
).columns

df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)


# -------------------------
# Mentés
# -------------------------

df_encoded.to_csv(output_path, index=False)

print("Encoding kész.")
print(df_encoded.head())

print("\nShape:")
print(df_encoded.shape)