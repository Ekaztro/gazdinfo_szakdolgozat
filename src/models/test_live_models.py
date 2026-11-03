
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.metrics import mean_absolute_error


# -------------------------
# Fájlok elérési útjai
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_PATH = BASE_DIR / "data" / "encoded" / "encoded_products.csv"
LIVE_PATH = BASE_DIR / "data" / "encoded" / "encoded_products_live.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "live_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Adatok betöltése
# -------------------------

train_df = pd.read_csv(TRAIN_PATH)
live_df = pd.read_csv(LIVE_PATH)

print("Tanítóadatok mérete:", train_df.shape)
print("Friss adatok mérete:", live_df.shape)


# -------------------------
# Jellemzők ellenőrzése
# -------------------------

target = "market_price"

if target not in train_df.columns or target not in live_df.columns:
    raise ValueError("A market_price oszlop nem található valamelyik adathalmazban.")

feature_columns = [col for col in train_df.columns if col != target]
live_feature_columns = [col for col in live_df.columns if col != target]

if feature_columns != live_feature_columns:
    raise ValueError("A tanító- és friss adatok jellemzőoszlopai nem egyeznek meg.")

print("A tanító- és friss adatok jellemzőoszlopai megegyeznek.")


# -------------------------
# Adatok csoportosítása
# -------------------------

# Régi tanítóadatok
train_low = train_df[train_df[target] <= 1].copy()

train_mid = train_df[
    (train_df[target] > 1) &
    (train_df[target] <= 5)
].copy()

# Friss tesztadatok
live_low = live_df[live_df[target] <= 1].copy()

live_mid = live_df[
    (live_df[target] > 1) &
    (live_df[target] <= 5)
].copy()

print("\nRégi LOW tanítóadatok:", len(train_low))
print("Régi MID tanítóadatok:", len(train_mid))

print("\nFriss LOW tesztadatok:", len(live_low))
print("Friss MID tesztadatok:", len(live_mid))


# -------------------------
# Modellek létrehozása
# -------------------------

# LOW - Random Forest
low_model = RandomForestRegressor(
    n_estimators=1000,
    max_depth=6,
    min_samples_leaf=2,
    min_samples_split=8,
    max_features=0.4,
    max_leaf_nodes=48,
    criterion="absolute_error",
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

# MID - AdaBoost
mid_model = AdaBoostRegressor(
    n_estimators=50,
    learning_rate=0.0125,
    loss="linear",
    random_state=42
)


# -------------------------
# Modell tanítása és tesztelése
# -------------------------

def test_model(model, train_data, live_data, dataset_name):

    if train_data.empty:
        print(f"\n{dataset_name}: nincs tanítóadat, a tesztelés kimarad.")
        return None

    if live_data.empty:
        print(f"\n{dataset_name}: nincs friss tesztadat, a tesztelés kimarad.")
        return None

    # Tanítóadatok szétválasztása
    X_train = train_data[feature_columns]
    y_train = np.log1p(train_data[target])

    # Modell tanítása az összes régi adaton
    model.fit(X_train, y_train)

    # Friss tesztadatok
    X_live = live_data[feature_columns]
    y_actual = live_data[target].to_numpy()

    # Előrejelzés
    predictions_log = model.predict(X_live)

    # Visszaalakítás eredeti árskálára
    predictions = np.expm1(predictions_log)

    # Negatív előrejelzések kizárása
    predictions = np.maximum(predictions, 0)

    # MAE kiszámítása
    mae = mean_absolute_error(y_actual, predictions)

    print(f"\n{dataset_name} eredményei:")
    print("Tanítóadatok száma:", len(train_data))
    print("Tesztadatok száma:", len(live_data))
    print(f"MAE: {mae:.6f} USD")

    # Részletes előrejelzések mentése
    results = pd.DataFrame({
        "dataset": dataset_name,
        "actual_price": y_actual,
        "predicted_price": predictions,
        "absolute_error": np.abs(y_actual - predictions)
    })

    return {
        "dataset": dataset_name,
        "count": len(live_data),
        "mae": mae,
        "predictions": results
    }


# -------------------------
# LOW és MID tesztelése
# -------------------------

low_result = test_model(
    low_model,
    train_low,
    live_low,
    "LOW"
)

mid_result = test_model(
    mid_model,
    train_mid,
    live_mid,
    "MID"
)


# -------------------------
# Eredmények mentése
# -------------------------

all_predictions = []
summary = []

for result in [low_result, mid_result]:

    if result is not None:
        all_predictions.append(result["predictions"])

        summary.append({
            "dataset": result["dataset"],
            "count": result["count"],
            "mae": result["mae"]
        })

if all_predictions:
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    predictions_df.to_csv(
        OUTPUT_DIR / "live_predictions.csv",
        index=False
    )

if summary:
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        OUTPUT_DIR / "live_scores.csv",
        index=False
    )

    print("\n-------------------------")
    print("ÖSSZESÍTETT EREDMÉNYEK")
    print("-------------------------")
    print(summary_df.to_string(index=False))

print("\nA tesztelés befejeződött.")
print("Eredmények mappája:", OUTPUT_DIR)
