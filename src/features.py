
"""
D05 - Feature Engineering
Trading Intelligent - Variante B02 (IWM)

Objectif:
- Construire des variables explicatives à partir des rendements IWM et SPY.
- Prévoir le rendement IWM de la séance suivante.
- Éviter toute fuite d'information future.
- Préserver les périodes Train / Validation / Test.
- Utiliser l'historique précédent pour calculer les indicateurs
  au début de Validation et de Test.

Important:
- Aucune normalisation ici.
- StandardScaler sera ajusté uniquement sur Train
  dans le module d'entraînement des modèles.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT_DIR / "data" / "processed" / "econometric_splits"

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "ml_splits"

SPLITS = {
    "train": INPUT_DIR / "train.csv",
    "validation": INPUT_DIR / "validation.csv",
    "test": INPUT_DIR / "test.csv",
}

DATE_CANDIDATES = ["Date", "date", "Datetime", "datetime"]

TARGET_COLUMN = "IWM_Return"
BENCHMARK_COLUMN = "SPY_Return"

# Historique utilisé pour construire les variables.
LAGS = [1, 2, 3, 5, 10]
WINDOWS = [5, 10, 20]


# ============================================================
# 2. CHARGEMENT ET VALIDATION DES DONNEES
# ============================================================

def load_split(path: Path, split_name: str) -> pd.DataFrame:
    """
    Charge un fichier CSV et vérifie les colonnes nécessaires.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable pour {split_name}: {path}"
        )

    df = pd.read_csv(path)

    # Recherche de la colonne de date.
    date_column = next(
        (col for col in DATE_CANDIDATES if col in df.columns),
        None
    )

    # Gestion d'un éventuel index sauvegardé dans le CSV.
    if date_column is None:
        unnamed = [
            col for col in df.columns
            if str(col).startswith("Unnamed:")
        ]

        if unnamed:
            date_column = unnamed[0]

    if date_column is None:
        raise ValueError(
            f"Aucune colonne de date détectée dans {path.name}. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    required_columns = [
        TARGET_COLUMN,
        BENCHMARK_COLUMN
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans {path.name}: {missing}"
        )

    df = df.rename(columns={date_column: "Date"})

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if df["Date"].duplicated().any():
        raise ValueError(
            f"Dates dupliquées dans {path.name}"
        )

    if not np.isfinite(
        df[required_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Valeurs non finies détectées dans {path.name}"
        )

    df = df.sort_values("Date").reset_index(drop=True)

    df["Split"] = split_name

    print(
        f"[OK] {split_name.upper():10s} : "
        f"{len(df)} observations | "
        f"{df['Date'].min().date()} -> "
        f"{df['Date'].max().date()}"
    )

    return df[["Date", TARGET_COLUMN, BENCHMARK_COLUMN, "Split"]]


# ============================================================
# 3. VERIFICATION DU DECOUPAGE TEMPOREL
# ============================================================

def validate_chronological_splits(data: pd.DataFrame) -> None:
    """
    Vérifie que Train précède Validation,
    et que Validation précède Test.
    """

    order = ["train", "validation", "test"]

    previous_max = None

    for split_name in order:

        subset = data[data["Split"] == split_name]

        if subset.empty:
            raise ValueError(
                f"Le split {split_name} est vide."
            )

        current_min = subset["Date"].min()
        current_max = subset["Date"].max()

        if previous_max is not None:
            if current_min <= previous_max:
                raise ValueError(
                    f"Chevauchement temporel détecté "
                    f"avant {split_name}."
                )

        previous_max = current_max


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Crée les variables explicatives.

    Toutes les variables sont disponibles à la clôture t.

    La cible est le rendement IWM de la séance t+1.

    Les calculs sont réalisés sur les données chronologiques
    concaténées afin de conserver l'historique aux frontières
    Train / Validation / Test.
    """

    df = data.copy()

    df = df.sort_values("Date").reset_index(drop=True)

    # --------------------------------------------------------
    # A. Rendements contemporains connus à la clôture t
    # --------------------------------------------------------

    df["IWM_Return_Current"] = df[TARGET_COLUMN]

    df["SPY_Return_Current"] = df[BENCHMARK_COLUMN]

    # --------------------------------------------------------
    # B. Lags des rendements IWM et SPY
    # --------------------------------------------------------

    for lag in LAGS:

        df[f"IWM_Lag_{lag}"] = (
            df[TARGET_COLUMN].shift(lag)
        )

        df[f"SPY_Lag_{lag}"] = (
            df[BENCHMARK_COLUMN].shift(lag)
        )

    # --------------------------------------------------------
    # C. Moyennes mobiles
    # --------------------------------------------------------

    for window in WINDOWS:

        df[f"IWM_MA_{window}"] = (
            df[TARGET_COLUMN]
            .rolling(window=window, min_periods=window)
            .mean()
        )

        df[f"SPY_MA_{window}"] = (
            df[BENCHMARK_COLUMN]
            .rolling(window=window, min_periods=window)
            .mean()
        )

    # --------------------------------------------------------
    # D. Volatilité historique roulante
    # --------------------------------------------------------

    for window in WINDOWS:

        df[f"IWM_Vol_{window}"] = (
            df[TARGET_COLUMN]
            .rolling(window=window, min_periods=window)
            .std(ddof=1)
        )

        df[f"SPY_Vol_{window}"] = (
            df[BENCHMARK_COLUMN]
            .rolling(window=window, min_periods=window)
            .std(ddof=1)
        )

    # --------------------------------------------------------
    # E. Momentum
    # --------------------------------------------------------

    for window in WINDOWS:

        df[f"IWM_Momentum_{window}"] = (
            df[TARGET_COLUMN]
            .rolling(window=window, min_periods=window)
            .sum()
        )

        df[f"SPY_Momentum_{window}"] = (
            df[BENCHMARK_COLUMN]
            .rolling(window=window, min_periods=window)
            .sum()
        )

    # --------------------------------------------------------
    # F. Cible : rendement IWM de la prochaine séance
    # --------------------------------------------------------

    df["Target"] = df[TARGET_COLUMN].shift(-1)

    # Date à laquelle la cible sera effectivement réalisée.
    df["Target_Date"] = df["Date"].shift(-1)

    # Split auquel appartient la séance cible.
    df["Target_Split"] = df["Split"].shift(-1)

    return df


# ============================================================
# 5. SELECTION DES VARIABLES
# ============================================================

def get_feature_columns():
    """
    Retourne la liste des variables explicatives.
    """

    columns = [
        "IWM_Return_Current",
        "SPY_Return_Current",
    ]

    for lag in LAGS:
        columns.extend([
            f"IWM_Lag_{lag}",
            f"SPY_Lag_{lag}",
        ])

    for window in WINDOWS:
        columns.extend([
            f"IWM_MA_{window}",
            f"SPY_MA_{window}",
            f"IWM_Vol_{window}",
            f"SPY_Vol_{window}",
            f"IWM_Momentum_{window}",
            f"SPY_Momentum_{window}",
        ])

    return columns


# ============================================================
# 6. PREPARATION DES TROIS DATASETS
# ============================================================

def prepare_ml_splits(df: pd.DataFrame):
    """
    Prépare X et y pour Train, Validation et Test.

    Une observation est conservée uniquement si :
    - Toutes ses variables sont disponibles.
    - Sa cible est disponible.
    - Sa cible appartient au même split que sa décision.

    Cette dernière condition empêche notamment d'utiliser
    la première observation de Validation comme cible Train.
    """

    feature_columns = get_feature_columns()

    results = {}

    for split_name in ["train", "validation", "test"]:

        subset = df[
            (df["Split"] == split_name)
            &
            (df["Target_Split"] == split_name)
        ].copy()

        # Suppression des premières lignes sans historique suffisant.
        subset = subset.dropna(
            subset=feature_columns + ["Target", "Target_Date"]
        )

        # Vérification des valeurs infinies.
        numeric_values = subset[
            feature_columns + ["Target"]
        ].to_numpy(dtype=float)

        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"Valeurs infinies ou non finies dans {split_name}."
            )

        # Métadonnées conservées pour la traçabilité.
        metadata = subset[
            ["Date", "Target_Date", "Split"]
        ].copy()

        X = subset[feature_columns].copy()

        y = subset["Target"].copy()

        results[split_name] = {
            "X": X,
            "y": y,
            "metadata": metadata,
            "data": pd.concat(
                [metadata, X, y.rename("Target")],
                axis=1
            )
        }

    return results


# ============================================================
# 7. EXPORT DES RESULTATS
# ============================================================

def save_results(results: dict, feature_columns: list):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name, content in results.items():

        output_path = (
            OUTPUT_DIR / f"{split_name}_features.csv"
        )

        content["data"].to_csv(
            output_path,
            index=False
        )

        print(
            f"[SAVED] {output_path.relative_to(ROOT_DIR)} "
            f"| {len(content['data'])} observations"
        )

    # Documentation des variables produites.
    metadata = {
        "project": "Trading Intelligent - B02 IWM",
        "target": "IWM_Return at t+1",
        "information_available_at": "Close of day t",
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "lags": LAGS,
        "rolling_windows": WINDOWS,
        "normalization": (
            "Not performed here. "
            "StandardScaler must be fitted on Train only."
        ),
        "splits": {
            name: len(content["data"])
            for name, content in results.items()
        }
    }

    metadata_path = OUTPUT_DIR / "features_metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"[SAVED] {metadata_path.relative_to(ROOT_DIR)}")


# ============================================================
# 8. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("D05 - FEATURE ENGINEERING | B02 - IWM")
    print("=" * 65)

    # Chargement des trois périodes.
    datasets = []

    for split_name, path in SPLITS.items():

        datasets.append(
            load_split(path, split_name)
        )

    # Concaténation chronologique.
    all_data = pd.concat(
        datasets,
        ignore_index=True
    )

    all_data = all_data.sort_values(
        "Date"
    ).reset_index(drop=True)

    # Vérification des périodes.
    validate_chronological_splits(all_data)

    print("\n[OK] Découpage temporel validé.")

    # Construction des variables.
    print("\nConstruction des variables explicatives...")

    featured_data = create_features(all_data)

    feature_columns = get_feature_columns()

    # Préparation des datasets.
    print("\nPréparation des datasets ML...")

    results = prepare_ml_splits(featured_data)

    # Export.
    print("\nExport des fichiers...")

    save_results(results, feature_columns)

    # Résumé.
    print("\n" + "=" * 65)
    print("RESUME FINAL")
    print("=" * 65)

    for split_name, content in results.items():

        print(
            f"{split_name.upper():12s} | "
            f"X = {content['X'].shape} | "
            f"y = {content['y'].shape}"
        )

    print(
        f"\nNombre total de features : {len(feature_columns)}"
    )

    print(
        f"Répertoire de sortie : {OUTPUT_DIR}"
    )

    print("\n[SUCCES] Feature Engineering terminé.")


if __name__ == "__main__":
    main()
