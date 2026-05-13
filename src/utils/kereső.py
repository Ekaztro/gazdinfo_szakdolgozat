import pandas as pd
from pathlib import Path

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

csv_path = BASE_DIR / "data" / "processed" / "cleaned_products.csv"

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(csv_path)

# -------------------------
# Inputok
# -------------------------

search_name = input("Kártyanév részlet: ")
search_color = input("Szín: ")

# -------------------------
# Szűrés
# -------------------------

results = df[
    df["name"].str.contains(
        search_name,
        case=False,
        na=False
    )
]

results = results[
    results["color"].str.contains(
        search_color,
        case=False,
        na=False
    )
]

# -------------------------
# Eredmények
# -------------------------

if results.empty:

    print("Nincs találat.")

else:

    print(f"\n{len(results)} találat:\n")

    for _, row in results.iterrows():

        print("=" * 60)

        print(f"Név: {row['name']}")
        print(f"Szín: {row['color']}")
        print(f"Típus: {row['type']}")
        print(f"Rarity: {row['rarity']}")

        print(f"Cost: {row['cost']}")
        print(f"Power: {row['power']}")
        print(f"Life: {row['life']}")

        print(f"Ár: ${row['market_price']}")

        print(f"Subtype: {row['subtypes']}")

        print("\nKépesség:")
        print(row['ability'])

        print("=" * 60)
        print()