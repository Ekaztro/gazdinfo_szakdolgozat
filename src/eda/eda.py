import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = BASE_DIR / "data" / "processed" / "cleaned_products.csv"

output_dir = BASE_DIR / "outputs" / "plots"
output_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

# -------------------------
# Alap statisztika
# -------------------------

print("\n=== DATASET INFO ===")
print(df.info())

print("\n=== LEÍRÓ STATISZTIKA ===")
print(df.describe())

# -------------------------
# Átlag ár rarity szerint
# -------------------------

print("\n=== RARITY VS ÁR ===")

rarity_price = (
    df.groupby("rarity")["market_price"]
    .mean()
    .sort_values(ascending=False)
)

print(rarity_price)

# -------------------------
# Type distribution
# -------------------------

print("\n=== TYPE DISTRIBUTION ===")

print(df["type"].value_counts())

# -------------------------
# Color distribution
# -------------------------

print("\n=== COLOR DISTRIBUTION ===")

print(df["color"].value_counts())

# -------------------------
# Power vs price correlation
# -------------------------

correlation = df["power"].corr(df["market_price"])

print("\n=== POWER / PRICE CORRELATION ===")
print(correlation)

# -------------------------
#  Hisztogram
# -------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    df["market_price"],
    bins=50
)

plt.xlabel("Market price")
plt.ylabel("Card count")
plt.title("Card price distribution")

# Mentés
plt.savefig(
    output_dir / "price_histogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()