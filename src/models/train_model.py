import pandas as pd
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = BASE_DIR / "data" / "encoded" / "encoded_products.csv"

output_dir = BASE_DIR / "outputs" / "plots"
output_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

# -------------------------
# Feature / target split
# -------------------------

X = df.drop(columns=["market_price"])

y = np.log1p(df["market_price"])

# -------------------------
# Train / test split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Modell létrehozása
# -------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# -------------------------
# Training
# -------------------------

print("Model training...")

model.fit(X_train, y_train)

# -------------------------
# Predikció
# -------------------------

predictions_log = model.predict(X_test)

predictions = np.expm1(predictions_log)

y_test_original = np.expm1(y_test)

# -------------------------
# Kiértékelés
# -------------------------

mae = mean_absolute_error(y_test_original, predictions)

print(f"\nMAE: {mae:.2f}")

# -------------------------
# Példa predikciók
# -------------------------

results = pd.DataFrame({
    "actual": y_test_original.values,
    "predicted": predictions
})

print("\nPélda predikciók:")
print(results.head(10))

# -------------------------
# Feature Importance
# -------------------------

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 feature:")
print(importance_df.head(10))

# -------------------------
# Error analysis
# -------------------------

results["error"] = abs(
    results["actual"] - results["predicted"]
)

worst_predictions = results.sort_values(
    by="error",
    ascending=False
)

print("\nLegrosszabb predikciók:")
print(worst_predictions.head(20))

# -------------------------------------
# Error analizis árkategoriák szerint
# -------------------------------------

results["price_range"] = pd.cut(
    results["actual"],
    bins=[0, 1, 5, 10, 20, 50, 100, 200],
)

range_errors = results.groupby(
    "price_range"
)["error"].mean()

plt.figure(figsize=(10, 6))

range_errors.plot(kind="bar")

plt.ylabel("Average prediction error")
plt.xlabel("Price range")
plt.title("Prediction error by price range")

plt.savefig(
    output_dir / "error_by_price_range.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# -------------------------------------
# actual vs preticted scatter plot
# -------------------------------------

plt.figure(figsize=(8,8))

plt.scatter(
    results["actual"],
    results["predicted"],
    alpha=0.5
)

plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs Predicted")

plt.savefig(
    output_dir / "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()