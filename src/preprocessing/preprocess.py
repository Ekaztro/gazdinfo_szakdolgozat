import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path
import re

# -------------------------
# Projekt root mappa
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

# -------------------------
# Fájlok
# -------------------------

input_path = BASE_DIR / "data" / "raw" / "products_4_30.csv"
output_path = BASE_DIR / "data" / "processed" / "cleaned_products.csv"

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
# Ability metaadat tisztítás
# -------------------------

def clean_ability(text):
    if pd.isna(text):
        return ""

    text = str(text)

    remove_patterns = [
        r"Disclaimer:.*",
        r"Copyright:.*",
        r"This card was reprinted.*",
        r"Note:.*",
        r"Officially.*",
        r"This card has been*",
        r"This card is officially.*"
    ]

    for pattern in remove_patterns:
        text = re.sub(
            pattern,
            "",
            text,
            flags=re.IGNORECASE
        )

    text = re.sub(
        r"\((?!\d+\))[^)]*\)",
        "",
        text
    )

    # felesleges szóközök törlése
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


df["ability"] = df["ability"].apply(clean_ability)

# -------------------------
# Numerikus oszlopok
# -------------------------

numeric_cols = [
    "market_price",
    "cost",
    "power",
    "life"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# market_price nélküli sorok törlése
df = df.dropna(subset=["market_price"])

# NaN -> 0
df[["cost", "power", "life"]] = df[
    ["cost", "power", "life"]
].fillna(0)

# -------------------------
# Szöveges oszlopok
# -------------------------

text_cols = [
    "type",
    "color",
    "subtypes",
    "rarity",
    "set_name",
    "ability"
]

for col in text_cols:
    df[col] = df[col].fillna("Unknown")

# whitespace tisztítás
df["name"] = df["name"].str.strip()

# -------------------------
# 0 ár törlése
# -------------------------

df = df[df["market_price"] > 0]

# -------------------------
# Drága outlierek törlése
# -------------------------

df = df[df["market_price"] <= 200]

# -------------------------
# Promo ritkaságú lapok törlése
# -------------------------

df = df[df["rarity"].str.lower() != "promo"]
df = df[df["rarity"].str.lower() != "treasure rare"]

# -------------------------
# Don lapok törlése
# -------------------------

df = df[df["type"].str.lower() != "don!!"]

# -------------------------
# Special edition lapok törlése
# -------------------------

bad_keywords = [
    "Winner",
    "Finalist",
    "Participant",
    "Participation",
    "Regional",
    "Manga",
    "Alt Art",
    "Alternate Art",
    "Serial",
    "(Gold)",
    "Treasure Cup",
    "Championship",
    "Promo Pack",
    "Celebration Pack",
    "Anniversary Set",
    "Chase Promo",
    "Special Goods",
    "Parallel",
    "Event Pack",
    "Gift Collection",
    "Store Tournament",
    "Anniversary Treasure",
    "Anniversary Tournament",
    "Premium Card Collection",
    "(SP)",
    "Tournament Pack",
    "(TR)",
    "Dash Pack",
    "Sealed Battle 2024 Vol. 2",
    "Welcome Pack",
    "(Full Art)",
    "Set Sail Event",
    "Sound Loader",
    "Judge Pack",
    "BANDAI Card Games",
    "Store Qualifier",
    "Sea Binder Set",
    "(Box Topper)",
    "(Wanted Poster)",
    "(Starter Deck 11: Uta Deck Battle)",
    "Limited Edition Vol. 3",
    "2025 New Year Event",
    "PSA Magazine Promo",
    "Day Dallas",
    "(Textured Foil)",
    "Sealed Battle 2023 Vol. 1",
    "Demo Deck 2023",
    "(Illustration Box"

]

pattern = "|".join(re.escape(word) for word in bad_keywords)

df = df[
    ~df["name"].str.contains(
        pattern,
        case=False,
        na=False
    )
]

# -------------------------
# Keresési név készítése duplikációhoz
# -------------------------

def create_card_key(name):

    name = str(name)

    # zárójeles részek törlése
    name = re.sub(
        r"\s*\([^)]*\)",
        "",
        name
    )

    # kötőjeles kiadásazonosítók törlése
    name = re.sub(
        r"\s+-\s+[A-Z]{1,4}\d{1,3}$",
        "",
        name
    )

    return name.strip()


df["card_key"] = df["name"].apply(create_card_key)

# -------------------------
# Azonos kártyák közül legolcsóbb megtartása
# -------------------------

card_identity = [
    "card_key",
    "type",
    "color",
    "cost",
    "power",
    "life",
    "ability",
    "rarity"
]

df = (
    df
    .sort_values("market_price")
    .drop_duplicates(
        subset=card_identity,
        keep="first"
    )
)

# -------------------------
# Text normalization
# -------------------------

def normalize_text(value):

    return (
        str(value)
        .lower()
        .replace(".", "")
        .replace(" ", "")
        .replace("-", "")
        .strip()
    )


# -------------------------
# Known card values
# -------------------------

all_names = set(
    normalize_text(create_card_key(x))
    for x in df["name"].dropna()
)


all_card_keys = set(
    normalize_text(x)
    for x in df["card_key"].dropna()
)


all_subtypes = set()

for value in df["subtypes"].dropna():

    for subtype in str(value).split(","):

        subtype = (
            subtype
            .replace("[", "")
            .replace("]", "")
            .replace("'", "")
            .strip()
        )

        if subtype:
            all_subtypes.add(
                normalize_text(subtype)
            )


# -------------------------
# Ability keyword extraction
# -------------------------


def extract_ability_keywords(row):

    ability = str(row["ability"])

    brackets = re.findall(
        r"\[([A-Za-z0-9:!×' +\-]+)]",
        ability
    )

    keywords = []

    for word in brackets:

        clean_word = normalize_text(word)

        # számok kidobása
        if clean_word.isdigit():
            continue

        # kártyanév
        if clean_word in all_names:
            continue


        # card_key
        if clean_word in all_card_keys:
            continue


        # subtype
        if clean_word in all_subtypes:
            continue


        keywords.append(
            word.strip()
        )


    return keywords

df["ability_keywords"] = df.apply(
    extract_ability_keywords,
    axis=1
)

# -------------------------
# Remove invalid ability keywords
# -------------------------

def validate_keywords(keywords):

    valid = []

    for k in keywords:

        k = k.strip()

        # túl hosszú szöveg nem keyword
        if len(k.split()) > 4:
            continue

        # mondat jellegű
        if ":" in k and len(k) > 20:
            continue

        # túl hosszú
        if len(k) > 40:
            continue

        valid.append(k)

    return valid


df["ability_keywords"] = df["ability_keywords"].apply(
    validate_keywords
)

# -------------------------
# Ability keyword normalization
# -------------------------

def normalize_keyword(keyword):

    keyword = keyword.strip()


    replacements = {

        # Activate
        "Activate:Main": "Activate: Main",

        # Play
        "On play": "On Play",
        "on play": "On Play",

        # DON
        "DON!!x1": "DON!! x1",
        "DON!!×1": "DON!! x1",

        "DON!!x2": "DON!! x2",
        "DON!!×2": "DON!! x2",

        "DON!!x3": "DON!! x3",
        "DON!!×3": "DON!! x3",

        # Rush
        "Rush: Character": "Rush"
    }


    if keyword in replacements:
        return replacements[keyword]


    return keyword



def normalize_keyword_list(keywords):

    result = []

    for k in keywords:

        k = normalize_keyword(k)

        if k not in result:
            result.append(k)

    return result



df["ability_keywords"] = df["ability_keywords"].apply(
    normalize_keyword_list
)

# -------------------------
# Debug ability keywords
# -------------------------

print("\n===== ABILITY KEYWORDS DEBUG =====")

for i, row in df.head(50).iterrows():

    print("KEYWORDS:")
    print(row["ability_keywords"])

print("\n===== UNIQUE KEYWORDS =====")

all_keywords = set()

for keywords in df["ability_keywords"]:
    if isinstance(keywords, list):
        for k in keywords:
            all_keywords.add(k)

print(sorted(all_keywords))

print("\nKeyword count:", len(all_keywords))

# -------------------------
# Új CSV mentése
# -------------------------

df.to_csv(output_path, index=False)

print("Tisztítás kész.")
print(df.head())
print(f"\nSorok száma: {len(df)}")