
"""
D05 - ML DATA PREPARATION
B02 - IWM

- Separates explanatory variables (X) and target (y)
- Checks missing and infinite values
- Fits StandardScaler on TRAIN only
- Applies the same scaler to VALIDATION and TEST
- Exports prepared datasets and scaler
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "processed" / "ml_splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "ml_ready"

SPLITS = ["train", "validation", "test"]

IDENTIFIER_COLS = ["Date", "Target_Date", "Split"]
TARGET_COL = "Target"


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_datasets():
    datasets = {}

    print("=" * 65)
    print("D05 - ML DATA PREPARATION | B02 - IWM")
    print("=" * 65)

    for split in SPLITS:
        file_path = INPUT_DIR / f"{split}_features.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {file_path}"
            )

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"Dataset {split} vide.")

        datasets[split] = df

        print(
            f"[OK] {split.upper():12} : "
            f"{len(df)} observations"
        )

    return datasets


# ============================================================
# 3. VALIDATE DATASETS
# ============================================================

def validate_datasets(datasets):
    print("\nVérification de la qualité des données...")

    reference_columns = list(datasets["train"].columns)

    for split, df in datasets.items():

        # Same columns in all datasets
        if list(df.columns) != reference_columns:
            raise ValueError(
                f"Les colonnes de {split} ne correspondent pas à Train."
            )

        # Required columns
        for col in IDENTIFIER_COLS + [TARGET_COL]:
            if col not in df.columns:
                raise ValueError(
                    f"Colonne obligatoire absente : {col}"
                )

        # Correct split label
        expected_split = split
        actual_splits = df["Split"].dropna().unique().tolist()

        if actual_splits != [expected_split]:
            raise ValueError(
                f"Split incorrect dans {split} : {actual_splits}"
            )

        # No missing values
        if df.isna().any().any():
            missing = df.isna().sum()
            missing = missing[missing > 0].to_dict()
            raise ValueError(
                f"Valeurs manquantes dans {split} : {missing}"
            )

        # Feature columns must be numeric
        feature_cols = [
            col for col in df.columns
            if col not in IDENTIFIER_COLS + [TARGET_COL]
        ]

        non_numeric = [
            col for col in feature_cols
            if not pd.api.types.is_numeric_dtype(df[col])
        ]

        if non_numeric:
            raise ValueError(
                f"Features non numériques dans {split} : {non_numeric}"
            )

        # Check infinite values
        numeric_data = df[feature_cols + [TARGET_COL]].to_numpy(
            dtype=float
        )

        if not np.isfinite(numeric_data).all():
            raise ValueError(
                f"Valeurs infinies détectées dans {split}."
            )

        # No duplicated dates
        if df["Date"].duplicated().any():
            raise ValueError(
                f"Dates dupliquées dans {split}."
            )

        # Target date must be after decision date
        dates = pd.to_datetime(df["Date"])
        target_dates = pd.to_datetime(df["Target_Date"])

        if not (target_dates > dates).all():
            raise ValueError(
                f"Target_Date incorrect dans {split}."
            )

        print(
            f"[OK] {split.upper():12} : "
            f"aucune valeur manquante ou infinie | "
            f"{len(feature_cols)} features"
        )

    print("\n[OK] Vérification des datasets terminée.")

    return feature_cols


# ============================================================
# 4. PREPARE X AND y
# ============================================================

def prepare_xy(datasets, feature_cols):
    prepared = {}

    for split, df in datasets.items():

        X = df[feature_cols].copy()
        y = df[TARGET_COL].copy()

        prepared[split] = {
            "X": X,
            "y": y,
            "identifiers": df[IDENTIFIER_COLS].copy()
        }

    return prepared


# ============================================================
# 5. STANDARDIZATION
# ============================================================

def scale_features(prepared, feature_cols):

    print("\nNormalisation des features avec StandardScaler...")

    scaler = StandardScaler()

    # IMPORTANT: fit only on TRAIN
    X_train_scaled = scaler.fit_transform(
        prepared["train"]["X"]
    )

    # VALIDATION and TEST: transform only
    X_validation_scaled = scaler.transform(
        prepared["validation"]["X"]
    )

    X_test_scaled = scaler.transform(
        prepared["test"]["X"]
    )

    scaled_data = {
        "train": X_train_scaled,
        "validation": X_validation_scaled,
        "test": X_test_scaled
    }

    for split, values in scaled_data.items():

        prepared[split]["X_scaled"] = pd.DataFrame(
            values,
            columns=feature_cols,
            index=prepared[split]["X"].index
        )

        print(
            f"[OK] {split.upper():12} : "
            f"X_scaled = {values.shape}"
        )

    return prepared, scaler


# ============================================================
# 6. EXPORT DATASETS AND SCALER
# ============================================================

def export_results(prepared, scaler, feature_cols):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:

        # Keep identifiers and target for traceability
        output_df = pd.concat(
            [
                prepared[split]["identifiers"],
                prepared[split]["X_scaled"],
                prepared[split]["y"].rename(TARGET_COL)
            ],
            axis=1
        )

        output_path = OUTPUT_DIR / f"{split}_ml.csv"
        output_df.to_csv(output_path, index=False)

        print(f"[SAVED] {output_path.name}")

    # Save fitted scaler
    scaler_path = OUTPUT_DIR / "standard_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(f"[SAVED] {scaler_path.name}")

    # Save feature names and preparation information
    metadata = {
        "project": "B02 - IWM",
        "target": TARGET_COL,
        "number_of_features": len(feature_cols),
        "features": feature_cols,
        "scaler": "StandardScaler",
        "scaler_fit_on": "train_only",
        "validation_and_test": "transform_only",
        "splits": {
            split: len(prepared[split]["y"])
            for split in SPLITS
        }
    }

    metadata_path = OUTPUT_DIR / "ml_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"[SAVED] {metadata_path.name}")


# ============================================================
# 7. MAIN
# ============================================================

def main():

    datasets = load_datasets()

    feature_cols = validate_datasets(datasets)

    prepared = prepare_xy(datasets, feature_cols)

    prepared, scaler = scale_features(
        prepared,
        feature_cols
    )

    export_results(
        prepared,
        scaler,
        feature_cols
    )

    print("\n" + "=" * 65)
    print("RESUME FINAL")
    print("=" * 65)

    for split in SPLITS:
        print(
            f"{split.upper():12} | "
            f"X = {prepared[split]['X_scaled'].shape} | "
            f"y = {prepared[split]['y'].shape}"
        )

    print(f"\nFeatures : {len(feature_cols)}")
    print(f"Sortie   : {OUTPUT_DIR}")
    print("\n[SUCCES] Preparation ML terminee.")


if __name__ == "__main__":
    main()
