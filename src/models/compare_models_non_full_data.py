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

df_low=df[df["market_price"] <= 1].copy()
df_mid=df[(df["market_price"] > 1) & (df["market_price"] <= 5)].copy()

def compare_models(df_data, dataset_name, output_dir):

    # -------------------------
    # Feature / target split
    # -------------------------

    X = df_data.drop(columns=["market_price"])

    y = np.log1p(df_data["market_price"])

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
        print(f"{dataset_name} - {model_name}")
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
        # Results DF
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

        if dataset_name == "LOW":
            price_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
            price_labels = [
                "$0–$0.20",
                "$0.20–$0.40",
                "$0.40–$0.60",
                "$0.60–$0.80",
                "$0.80–$1.00"
            ]

        elif dataset_name == "MID":
            price_bins = [1, 2, 3, 4, 5]
            price_labels = [
                "$1–$2",
                "$2–$3",
                "$3–$4",
                "$4–$5"
            ]

        results["price_range"] = pd.cut(
            results["actual"],
            bins=price_bins,
            labels=price_labels,
            include_lowest=True
        )

        range_errors = results.groupby(
            "price_range",
            observed=False
        )["error"].mean()

        plt.figure(figsize=(12, 8))

        range_errors.plot(kind="bar")

        plt.ylabel("Average prediction error")
        plt.xlabel("Price range")
        plt.title(
            f"Error by price range - {dataset_name} - {model_name}"
        )

        plt.savefig(
            output_dir /
            f"{safe_name}_error_by_price_range.png",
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

        if dataset_name == "LOW":
            plt.xlim(0, 1)
            plt.ylim(0, 1)

            plt.xticks(np.arange(0, 1.1, 0.1))
            plt.yticks(np.arange(0, 1.1, 0.1))

        elif dataset_name == "MID":
            plt.xlim(1, 5)
            plt.ylim(1, 5)

            plt.xticks(np.arange(1, 5.5, 0.5))
            plt.yticks(np.arange(1, 5.5, 0.5))

        plt.xlabel("Actual price")
        plt.ylabel("Predicted price")

        plt.title(
            f"Actual vs Predicted - {dataset_name} - {model_name}"
        )

        plt.savefig(
            output_dir /
            f"{safe_name}_actual_vs_predicted.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("\n")
    print("=" * 50)
    print(f"ÖSSZES MODELL - {dataset_name}")
    print("=" * 50)

    scores_df = pd.DataFrame(all_scores)

    scores_df = scores_df.sort_values("mae")

    print(scores_df)

    return scores_df

# -------------------------
# Kimeneti mappák
# -------------------------

low_output_dir = output_dir / "low"
mid_output_dir = output_dir / "mid"

low_output_dir.mkdir(parents=True, exist_ok=True)
mid_output_dir.mkdir(parents=True, exist_ok=True)


# -------------------------
# Low modellek
# -------------------------

low_scores = compare_models(
    df_low,
    "LOW",
    low_output_dir
)


# -------------------------
# Mid modellek
# -------------------------

mid_scores = compare_models(
    df_mid,
    "MID",
    mid_output_dir
)