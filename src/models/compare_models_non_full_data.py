import pandas as pd
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use("Agg")
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# -------------------------
# Path setup
# -------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

input_path = BASE_DIR / "data" / "encoded" / "encoded_products.csv"

output_dir = BASE_DIR / "outputs" / "plots" / "non_full_data"
output_dir.mkdir(parents=True, exist_ok=True)

# -------------------------
# CSV betöltés
# -------------------------

df = pd.read_csv(input_path)

df_non_full = df[df["market_price"] <= 5].copy()

print(df_non_full.isnull().sum().sum())

print(df_non_full["market_price"].describe())


# -------------------------
# Feature / target split
# -------------------------

X = df_non_full.drop(columns=["market_price"])

y = np.log1p(df_non_full["market_price"])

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

models = {
    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ),

    "LightGBM": LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        random_state=42
    ),

    "AdaBoost": AdaBoostRegressor(
        n_estimators=200,
        learning_rate=0.05,
        random_state=42
    )
}

# -------------------------
# Modellek kiértékelése
# -------------------------

all_scores = []
y_test_original = np.expm1(y_test)

for model_name, model in models.items():

    print(f"\n{'='*50}")
    print(model_name)
    print(f"{'='*50}")

    # -------------------------
    # Training
    # -------------------------

    model.fit(X_train, y_train)

    # -------------------------
    # Predikció
    # -------------------------

    predictions_log = model.predict(X_test)

    predictions = np.expm1(predictions_log)

    predictions = np.maximum(
        predictions,
        0
    )

    # -------------------------
    # Kiértékelés
    # -------------------------

    mae = mean_absolute_error(
        y_test_original,
        predictions
    )

    log_mae = mean_absolute_error(
        y_test,
        predictions_log
    )

    all_scores.append({
        "model": model_name,
        "mae": mae
    })

    print(f"MAE: {mae:.2f}")


    # -------------------------
    # Feature Importance
    # -------------------------

    if hasattr(model, "feature_importances_"):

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
    # Results DF (KÖTELEZŐ a plotokhoz)
    # -------------------------

    results = pd.DataFrame({
        "actual": y_test_original.values,
        "predicted": predictions
    })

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

    safe_name = model_name.replace(" ", "_")

    # -------------------------
    # Error by price range
    # -------------------------

    results["price_range"] = pd.cut(
        results["actual"],
        bins=[0, 1, 2, 3, 4, 5]
    )

    range_errors = results.groupby("price_range")["error"].mean()

    plt.figure(figsize=(12, 8))
    range_errors.plot(kind="bar")

    plt.ylabel("Average prediction error")
    plt.xlabel("Price range")
    plt.title(f"Error by price range - {model_name}")

    plt.savefig(
        output_dir / f"{safe_name}_error_by_price_range_non_full.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # -------------------------
    # Actual vs Predicted
    # -------------------------

    plt.figure(figsize=(10, 10))

    plt.scatter(
        results["actual"],
        results["predicted"],
        alpha=0.5
    )

    plt.xlim(0, 5)
    plt.ylim(0, 5)

    plt.xticks(np.arange(0, 5.5, 0.5))
    plt.yticks(np.arange(0, 5.5, 0.5))

    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title(f"Actual vs Predicted - {model_name}")

    plt.savefig(
        output_dir / f"{safe_name}_actual_vs_predicted_non_full.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

print("\n")
print("="*50)
print("ÖSSZES MODELL")
print("="*50)

scores_df = pd.DataFrame(all_scores)

scores_df = scores_df.sort_values("mae")

print(scores_df)