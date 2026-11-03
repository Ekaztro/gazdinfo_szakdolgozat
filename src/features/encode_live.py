import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
import re
import ast

BASE_DIR = Path(__file__).resolve().parents[2]

training_input_path = BASE_DIR / "data" / "processed" / "cleaned_products.csv"
live_input_path = BASE_DIR / "data" / "processed" / "cleaned_products_live.csv"

training_encoded_path = BASE_DIR / "data" / "encoded" / "encoded_products.csv"
output_path = BASE_DIR / "data" / "encoded" / "encoded_products_live.csv"

# -------------------------
# Adatok betöltése
# -------------------------

training_df = pd.read_csv(training_input_path)
live_df = pd.read_csv(live_input_path)

# -------------------------
# Subtype feldolgozása
# -------------------------

def clean_subtypes(text):
    if pd.isna(text):
        return []

    values = []

    for s in str(text).split(","):
        s = s.strip()

        if not s:
            continue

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


training_df["subtypes"] = training_df["subtypes"].fillna("Unknown")
live_df["subtypes"] = live_df["subtypes"].fillna("Unknown")

training_df["subtypes"] = training_df["subtypes"].apply(clean_subtypes)
live_df["subtypes"] = live_df["subtypes"].apply(clean_subtypes)

mlb_subtypes = MultiLabelBinarizer()

mlb_subtypes.fit(training_df["subtypes"])

subtype_encoded = pd.DataFrame(
    mlb_subtypes.transform(live_df["subtypes"]),
    columns=[f"subtype_{x}" for x in mlb_subtypes.classes_],
    index=live_df.index
)

live_df = pd.concat([live_df, subtype_encoded], axis=1)

# -------------------------
# Ability subtype kódolása
# -------------------------

training_ability = training_df["ability"].fillna("").astype(str)
live_ability = live_df["ability"].fillna("").astype(str)

ability_subtype_encoded = pd.DataFrame({
    f"ability_subtype_{subtype}": live_ability.str.contains(
        re.escape(subtype),
        case=False,
        regex=True,
        na=False
    ).astype(int)
    for subtype in mlb_subtypes.classes_
}, index=live_df.index)

# Csak azok a subtype jellemzők maradnak,
# amelyek a régi tanítóadatokban is előfordultak.

training_ability_subtype_columns = [
    f"ability_subtype_{subtype}"
    for subtype in mlb_subtypes.classes_
    if training_ability.str.contains(
        re.escape(subtype),
        case=False,
        regex=True,
        na=False
    ).any()
]

ability_subtype_encoded = ability_subtype_encoded[
    training_ability_subtype_columns
]

live_df = pd.concat([live_df, ability_subtype_encoded], axis=1)

# -------------------------
# Ability keywords feldolgozása
# -------------------------

def parse_keywords(value):
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []


def remove_duplicates(values):
    if not isinstance(values, list):
        return []

    return list(dict.fromkeys(values))


training_df["ability_keywords"] = training_df["ability_keywords"].apply(parse_keywords)
live_df["ability_keywords"] = live_df["ability_keywords"].apply(parse_keywords)

training_df["ability_keywords"] = training_df["ability_keywords"].apply(remove_duplicates)
live_df["ability_keywords"] = live_df["ability_keywords"].apply(remove_duplicates)

mlb_keywords = MultiLabelBinarizer()

mlb_keywords.fit(training_df["ability_keywords"])

keyword_encoded = pd.DataFrame(
    mlb_keywords.transform(live_df["ability_keywords"]),
    columns=[
        f"keyword_{x.replace(':', '_')}"
        for x in mlb_keywords.classes_
    ],
    index=live_df.index
)

live_df = pd.concat([live_df, keyword_encoded], axis=1)

# -------------------------
# Eredeti szöveges oszlopok eltávolítása
# -------------------------

drop_columns = [
    "name",
    "ability",
    "set_name",
    "subtypes",
    "card_key",
    "ability_keywords"
]

live_df = live_df.drop(columns=drop_columns)

# -------------------------
# Kategorikus változók kódolása
# -------------------------

categorical_cols = ["type", "color", "rarity"]

live_encoded = pd.get_dummies(
    live_df,
    columns=categorical_cols
)

bool_cols = live_encoded.select_dtypes(include="bool").columns

live_encoded[bool_cols] = live_encoded[bool_cols].astype(int)

# -------------------------
# Oszlopok összehangolása
# -------------------------

training_columns = pd.read_csv(
    training_encoded_path,
    nrows=0
).columns.tolist()

missing_columns = [
    col for col in training_columns
    if col not in live_encoded.columns
]

extra_columns = [
    col for col in live_encoded.columns
    if col not in training_columns
]

print("Hiányzó oszlopok a friss adatokból:", len(missing_columns))
print("Új, a tanítóadatokban nem szereplő oszlopok:", len(extra_columns))
print("Az új oszlopok nevei:", extra_columns)

# A régi tanítóadatok oszlopsorrendjének és szerkezetének megtartása.
# A hiányzó oszlopok értéke 0 lesz.

live_encoded = live_encoded.reindex(
    columns=training_columns,
    fill_value=0
)

# -------------------------
# Mentés
# -------------------------

live_encoded.to_csv(output_path, index=False)

print("\nLive encoding kész.")
print(live_encoded.head())
print("\nShape:")
print(live_encoded.shape)

print("\nAz eredeti tanítóadatok alakja:")
print(pd.read_csv(training_encoded_path).shape)

print("\nAz oszlopok sorrendje és neve megegyezik:")
print(
    live_encoded.columns.tolist()
    == training_columns
)