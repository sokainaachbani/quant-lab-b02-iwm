import csv
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import sklearn

from src import strategy as s


# ============================================================
# D08 - PAPER TRADING
# Gel et horodatage de la strategie
# B02 - IWM
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "configs" / "paper_trading.json"


# ============================================================
# 1. Calcul des empreintes des fichiers
# ============================================================

def sha(path):

    data = path.read_bytes()

    # Uniformisation des fins de ligne Windows/Linux
    if path.suffix == ".py":
        data = data.replace(b"\r\n", b"\n")

    return hashlib.sha256(data).hexdigest()


# ============================================================
# 2. Construction de la configuration
# ============================================================

def build_config():

    # --------------------------------------------------------
    # A. Chargement du modele Random Forest optimise
    # --------------------------------------------------------

    manifest = (
        ROOT / "models" / "optimized"
        / "frozen_models_manifest.json"
    )

    rf = json.loads(
        manifest.read_text(encoding="utf-8")
    )["models"]["random_forest"]

    model = ROOT / rf["file"]

    # Verification de l'integrite du modele
    if sha(model) != rf["sha256"].lower():

        raise ValueError(
            "Modele RF different du manifeste."
        )

    # --------------------------------------------------------
    # B. Recuperation des parametres GARCH
    # --------------------------------------------------------

    params = (
        ROOT / "reports" / "risk_ml"
        / "parametres_train.csv"
    )

    with params.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = [

            r for r in csv.DictReader(f)

            if r["Modele"] == "random_forest"

            and r["Risque"] == "GARCH(1,1)"
        ]

    if len(rows) != 1:

        raise ValueError(
            "Ligne RF + GARCH absente ou dupliquee."
        )

    # --------------------------------------------------------
    # C. Recuperation des variables explicatives
    # --------------------------------------------------------

    features = (
        ROOT / "data" / "processed"
        / "ml_splits" / "validation_features.csv"
    )

    # Lecture des noms de colonnes uniquement
    with features.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        cols = [

            c for c in next(csv.reader(f))

            if c not in {
                "Date",
                "Target_Date",
                "Split",
                "Target"
            }
        ]

    if len(cols) != 30 or len(set(cols)) != 30:

        raise ValueError(
            "Les 30 variables attendues sont introuvables."
        )

    # --------------------------------------------------------
    # D. Recuperation des regles du D06
    # --------------------------------------------------------

    rules = {

        "initial_capital_usd":
            s.INITIAL_CAPITAL,

        "fee":
            s.TRANSACTION_FEE,

        "slippage":
            s.SLIPPAGE,

        "entry_threshold":
            s.ENTRY_THRESHOLD,

        "target_volatility":
            s.TARGET_VOLATILITY,

        "rebalance_band":
            s.REBALANCE_BAND,

        "trading_days":
            s.TRADING_DAYS
    }

    # --------------------------------------------------------
    # E. Scripts a surveiller
    # --------------------------------------------------------

    files = [

        "src/strategy.py",

        "src/backtest.py",

        "src/forecast_volatility_ml.py",

        "src/ml_common.py"
    ]

    # --------------------------------------------------------
    # F. Configuration complete du Paper Trading
    # --------------------------------------------------------

    return {

        "version": "B02-D08-v1",

        "mode": "paper_only",

        "asset": "IWM",

        "market_feature": "SPY",

        "market_timezone": "America/New_York",

        "minimum_sessions": 5,

        "decision": "after_close_t",

        "execution": "next_session_open",

        "position": "long_cash_whole_shares",

        "initial_shares": 0,

        "signal_transform": "expm1",

        "rules": rules,

        "rf": rf,

        "features": cols,

        "standardize": False,

        "garch": {

            k: float(rows[0][k])

            for k in [
                "Omega_pct2",
                "Alpha",
                "Beta",
                "Nu"
            ]
        },

        "code_sha256": {

            p: sha(ROOT / p)

            for p in files
        }
    }


# ============================================================
# 3. Gel de la strategie
# ============================================================

def main():

    print("=" * 65)
    print("D08 - GEL DE LA STRATEGIE")
    print("=" * 65)

    # Verification de la version sklearn
    if sklearn.__version__ != "1.9.1":

        raise RuntimeError(
            "Utiliser scikit-learn 1.9.1 dans .venv-d08."
        )

    config = build_config()

    # Creation du dossier configs
    OUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Cas 1 : strategie deja gelee
    # --------------------------------------------------------

    if OUT.exists():

        saved = json.loads(
            OUT.read_text(encoding="utf-8")
        )

        if saved["config"] != config:

            raise RuntimeError(
                "Ecart avec la version gelee. "
                "Fichier initial conserve."
            )

        print(
            "[OK] Configuration identique. "
            "Gel initial conserve."
        )

    # --------------------------------------------------------
    # Cas 2 : premier gel de la strategie
    # --------------------------------------------------------

    else:

        saved = {

            "frozen_at_utc": datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),

            "sklearn_version": sklearn.__version__,

            "config": config
        }

        content = json.dumps(
            saved,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

        # Mode x pour interdire l'ecrasement
        # d'un fichier existant

        with OUT.open(
            "x",
            encoding="utf-8"
        ) as f:

            f.write(content + "\n")

        print("[OK] Strategie D08 gelee.")

    # ========================================================
    # 4. Affichage des resultats
    # ========================================================

    print("\n1. INFORMATIONS GENERALES")

    print("Version :", config["version"])

    print("Date du gel UTC :", saved["frozen_at_utc"])

    print("Mode :", config["mode"])

    print("Actif :", config["asset"])

    print(
        "Nombre minimum de seances :",
        config["minimum_sessions"]
    )

    print("\n2. PARAMETRES DE LA STRATEGIE")

    for key, value in config["rules"].items():

        print(f"{key} : {value}")

    print("\n3. MODELES")

    print("Modele RF :", config["rf"]["model"])

    print(
        "Nombre de variables :",
        len(config["features"])
    )

    print(
        "Standardisation :",
        config["standardize"]
    )

    print("\n4. PARAMETRES GARCH")

    for key, value in config["garch"].items():

        print(f"{key} : {value}")

    print("\n5. TRACABILITE")

    print("Fichier :", OUT)

    print("SHA-256 :", sha(OUT))

    print("\nGel de la strategie verifie.")


# ============================================================
# 5. Execution
# ============================================================

if __name__ == "__main__":
    main()