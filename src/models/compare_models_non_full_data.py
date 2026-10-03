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

    # =========================================================
    # LOW modellek
    # =========================================================

    if dataset_name == "LOW":

        models = {

            # -------------------------
            # Decision Tree
            # -------------------------

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            # -------------------------
            # Random Forest
            # -------------------------

            "Random Forest": RandomForestRegressor(
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 1": RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 2": RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 3": RandomForestRegressor(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 4": RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 5": RandomForestRegressor(
                n_estimators=400,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 6": RandomForestRegressor(
                n_estimators=300,
                max_depth=7,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 7": RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 8": RandomForestRegressor(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 9": RandomForestRegressor(
                n_estimators=300,
                max_depth=9,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # Extra Trees
            # -------------------------

            "Extra Trees": ExtraTreesRegressor(
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # Gradient Boosting
            # -------------------------

            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            ),

            "Gradient Boosting - 1": GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 2": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.04,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 3": GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 4": GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            ),

            # -------------------------
            # XGBoost
            # -------------------------

            "XGBoost": XGBRegressor(
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 1": XGBRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 2": XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 3": XGBRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 4": XGBRegressor(
                n_estimators=400,
                learning_rate=0.02,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 5": XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=2,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 6": XGBRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=4,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 7": XGBRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 8": XGBRegressor(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 9": XGBRegressor(
                n_estimators=200,
                learning_rate=0.04,
                max_depth=3,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost - 10": XGBRegressor(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=4,
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # LightGBM
            # -------------------------

            "LightGBM": LGBMRegressor(
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 1": LGBMRegressor(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 2": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 3": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 4": LGBMRegressor(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 5": LGBMRegressor(
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 6": LGBMRegressor(
                n_estimators=100,
                learning_rate=0.03,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 7": LGBMRegressor(
                n_estimators=150,
                learning_rate=0.04,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            # -------------------------
            # Hist Gradient Boosting
            # -------------------------

            "Hist Gradient Boosting": HistGradientBoostingRegressor(
                random_state=42
            ),

            "Hist Gradient Boosting - 1": HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=42
            ),

            "Hist Gradient Boosting - 2": HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=42
            ),

            "Hist Gradient Boosting - 3": HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.04,
                max_leaf_nodes=15,
                random_state=42
            ),

            # -------------------------
            # AdaBoost
            # -------------------------

            "AdaBoost": AdaBoostRegressor(
                random_state=42
            )

        }


    # =========================================================
    # MID modellek
    # =========================================================

    else:

        models = {

            # -------------------------
            # Decision Tree
            # -------------------------

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            # -------------------------
            # Random Forest
            # -------------------------

            "Random Forest": RandomForestRegressor(
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 1": RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 2": RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 3": RandomForestRegressor(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 4": RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 5": RandomForestRegressor(
                n_estimators=400,
                max_depth=8,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 6": RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 7": RandomForestRegressor(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 8": RandomForestRegressor(
                n_estimators=300,
                max_depth=7,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            "Random Forest - 9": RandomForestRegressor(
                n_estimators=300,
                max_depth=9,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # Extra Trees
            # -------------------------

            "Extra Trees": ExtraTreesRegressor(
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # Gradient Boosting
            # -------------------------

            "Gradient Boosting": GradientBoostingRegressor(
                random_state=42
            ),

            "Gradient Boosting - 1": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 2": GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 3": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 4": GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.04,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 5": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.04,
                max_depth=2,
                random_state=42
            ),

            "Gradient Boosting - 6": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            ),

            "Gradient Boosting - 7": GradientBoostingRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            ),

            # -------------------------
            # XGBoost
            # -------------------------

            "XGBoost": XGBRegressor(
                random_state=42,
                n_jobs=-1
            ),

            # -------------------------
            # LightGBM
            # -------------------------

            "LightGBM": LGBMRegressor(
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 1": LGBMRegressor(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 2": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 3": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 4": LGBMRegressor(
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 5": LGBMRegressor(
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            "LightGBM - 6": LGBMRegressor(
                n_estimators=100,
                learning_rate=0.04,
                num_leaves=15,
                random_state=42,
                n_jobs=-1,
                verbosity=-1
            ),

            # -------------------------
            # Hist Gradient Boosting
            # -------------------------

            "Hist Gradient Boosting": HistGradientBoostingRegressor(
                random_state=42
            ),

            "Hist Gradient Boosting - 1": HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=42
            ),

            "Hist Gradient Boosting - 2": HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=42
            ),

            "Hist Gradient Boosting - 3": HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.03,
                max_leaf_nodes=31,
                random_state=42
            ),

            "Hist Gradient Boosting - 4": HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=10,
                random_state=42
            ),

            "Hist Gradient Boosting - 5": HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.03,
                max_leaf_nodes=31,
                random_state=42
            ),

            "Hist Gradient Boosting - 6": HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.03,
                max_leaf_nodes=31,
                random_state=42
            ),

            # -------------------------
            # AdaBoost
            # -------------------------

            "AdaBoost": AdaBoostRegressor(
                random_state=42
            ),

            "AdaBoost - 1": AdaBoostRegressor(
                n_estimators=50,
                learning_rate=0.05,
                random_state=42
            ),

            "AdaBoost - 2": AdaBoostRegressor(
                n_estimators=100,
                learning_rate=0.05,
                random_state=42
            ),

            "AdaBoost - 3": AdaBoostRegressor(
                n_estimators=150,
                learning_rate=0.05,
                random_state=42
            ),

            "AdaBoost - 4": AdaBoostRegressor(
                n_estimators=100,
                learning_rate=0.03,
                random_state=42
            ),

            "AdaBoost - 5": AdaBoostRegressor(
                n_estimators=100,
                learning_rate=0.1,
                random_state=42
            ),

            "AdaBoost - 6": AdaBoostRegressor(
                n_estimators=75,
                learning_rate=0.05,
                random_state=42
            ),

            "AdaBoost - 7": AdaBoostRegressor(
                n_estimators=125,
                learning_rate=0.05,
                random_state=42
            ),

            "AdaBoost - 8": AdaBoostRegressor(
                n_estimators=100,
                learning_rate=0.04,
                random_state=42
            )

        }

    # =========================================================
    # MODELLEK KIÉRTÉKELÉSE
    # =========================================================

    all_scores = []

    y_test_original = np.expm1(y_test)

    for model_name, model in models.items():

        print(f"\n{'=' * 60}")
        print(f"{dataset_name} - {model_name}")
        print(f"{'=' * 60}")

        # -------------------------
        # Training
        # -------------------------

        model.fit(
            X_train,
            y_train
        )

        # -------------------------
        # Predikció
        # -------------------------

        predictions_log = model.predict(
            X_test
        )

        predictions = np.expm1(
            predictions_log
        )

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

        print(f"MAE: {mae:.4f}")

        # =====================================================
        # Feature Importance
        # =====================================================

        if hasattr(model, "feature_importances_"):
            importance_df = pd.DataFrame({
                "feature": X.columns,
                "importance": model.feature_importances_
            })

            importance_df = importance_df.sort_values(
                by="importance",
                ascending=False
            )

            #print("\nTop 10 feature:")
            #print(
            #    importance_df.head(10)
            #)

        # =====================================================
        # Results DF
        # =====================================================

        results = pd.DataFrame({
            "actual": y_test_original.values,
            "predicted": predictions
        })

        # =====================================================
        # Error analysis
        # =====================================================

        results["error"] = abs(
            results["actual"] -
            results["predicted"]
        )

        worst_predictions = results.sort_values(
            by="error",
            ascending=False
        )

        #print("\nLegrosszabb predikciók:")
        #print(
        #    worst_predictions.head(20)
        #)

        # =====================================================
        # Biztonságos fájlnév
        # =====================================================

        safe_name = (
            model_name
            .replace(" ", "_")
        )

        # =====================================================
        # Error by price range
        # =====================================================

        if dataset_name == "LOW":

            price_bins = [
                0,
                0.2,
                0.4,
                0.6,
                0.8,
                1.0
            ]

            price_labels = [
                "$0–$0.20",
                "$0.20–$0.40",
                "$0.40–$0.60",
                "$0.60–$0.80",
                "$0.80–$1.00"
            ]

        elif dataset_name == "MID":

            price_bins = [
                1,
                2,
                3,
                4,
                5
            ]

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

        # -------------------------
        # Plot
        # -------------------------

        plt.figure(
            figsize=(12, 8)
        )

        range_errors.plot(
            kind="bar"
        )

        plt.ylabel(
            "Average prediction error"
        )

        plt.xlabel(
            "Price range"
        )

        plt.title(
            f"Error by price range - "
            f"{dataset_name} - "
            f"{model_name}"
        )

        plt.savefig(
            output_dir /
            f"{safe_name}_error_by_price_range.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        # =====================================================
        # Actual vs Predicted
        # =====================================================

        plt.figure(
            figsize=(10, 10)
        )

        plt.scatter(
            results["actual"],
            results["predicted"],
            alpha=0.5
        )

        if dataset_name == "LOW":

            plt.xlim(
                0,
                1
            )

            plt.ylim(
                0,
                1
            )

            plt.xticks(
                np.arange(
                    0,
                    1.1,
                    0.1
                )
            )

            plt.yticks(
                np.arange(
                    0,
                    1.1,
                    0.1
                )
            )


        elif dataset_name == "MID":

            plt.xlim(
                1,
                5
            )

            plt.ylim(
                1,
                5
            )

            plt.xticks(
                np.arange(
                    1,
                    5.5,
                    0.5
                )
            )

            plt.yticks(
                np.arange(
                    1,
                    5.5,
                    0.5
                )
            )

        plt.xlabel(
            "Actual price"
        )

        plt.ylabel(
            "Predicted price"
        )

        plt.title(
            f"Actual vs Predicted - "
            f"{dataset_name} - "
            f"{model_name}"
        )

        plt.savefig(
            output_dir /
            f"{safe_name}_actual_vs_predicted.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # =========================================================
    # ÖSSZES MODELL EREDMÉNYE
    # =========================================================

    print("\n")
    print("=" * 60)
    print(f"ÖSSZES MODELL - {dataset_name}")
    print("=" * 60)

    scores_df = pd.DataFrame(
        all_scores
    )

    scores_df = scores_df.sort_values(
        "mae"
    )

    print(
        scores_df.to_string(
            index=False
        )
    )

    return scores_df


# =========================================================
# Kimeneti mappák
# =========================================================

low_output_dir = (
        output_dir /
        "low"
)

mid_output_dir = (
        output_dir /
        "mid"
)

low_output_dir.mkdir(
    parents=True,
    exist_ok=True
)

mid_output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# =========================================================
# LOW modellek
# =========================================================

low_scores = compare_models(
    df_low,
    "LOW",
    low_output_dir
)

# =========================================================
# MID modellek
# =========================================================

mid_scores = compare_models(
    df_mid,
    "MID",
    mid_output_dir
)