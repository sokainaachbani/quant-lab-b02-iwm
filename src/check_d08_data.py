import hashlib
import json
import joblib
import numpy as np
import pandas as pd

from src.ml_common import ROOT, load_xy


# ============================================================
# D08 - PAPER TRADING
# Verification des modeles sauvegardes du D05
# B02 - IWM
# ============================================================


def main():

    print("=" * 65)
    print("D08 - VERIFICATION DES MODELES")
    print("=" * 65)

    # ========================================================
    # 1. Chargement du manifeste des modeles optimises
    # ========================================================

    folder = ROOT / "reports" / "risk_ml"

    manifest = (
        ROOT / "models" / "optimized"
        / "frozen_models_manifest.json"
    )

    cfg = json.loads(
        manifest.read_text(encoding="utf-8")
    )["models"]["random_forest"]

    path = ROOT / cfg["file"]

    print("\n1. MODELE RANDOM FOREST")

    print("Modele :", cfg["model"])
    print("Fichier :", path)

    print("\nHyperparametres :")

    for key, value in cfg["hyperparameters"].items():
        print(f"{key} : {value}")

    # ========================================================
    # 2. Verification de l'integrite du modele
    # ========================================================

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != cfg["sha256"].lower():

        raise ValueError(
            "Le modele differe du manifeste D05."
        )

    print("\n[OK] Empreinte du modele conforme au manifeste.")

    # Chargement du modele sauvegarde du projet
    model = joblib.load(path)

    print("Type du modele :", type(model).__name__)

    # ========================================================
    # 3. Chargement des variables de validation
    # ========================================================

    print("\n2. VERIFICATION DES VARIABLES")

    X, _, dates = load_xy("validation")

    keys = ["Date", "Target_Date"]

    raw = pd.read_csv(
        ROOT / "data" / "processed"
        / "ml_splits" / "validation_features.csv",
        parse_dates=keys
    )

    ref = pd.read_csv(
        folder / "B02_RF_GARCH_validation.csv",
        parse_dates=keys
    )

    print("Dimensions X :", X.shape)
    print("Dimensions reference :", ref.shape)

    # Verification du nombre d'observations

    if (
        len(X) != 501
        or len(raw) != 501
        or len(ref) != 501
    ):

        raise ValueError(
            "Nombre de lignes inattendu."
        )

    # ========================================================
    # 4. Verification de la chronologie
    # ========================================================

    for col in keys:

        expected = ref[col].tolist()

        if (
            pd.to_datetime(dates[col]).tolist() != expected
            or raw[col].tolist() != expected
        ):

            raise ValueError(
                f"Dates mal alignees : {col}"
            )

    if (
        ref["Target_Date"].tolist()[:-1]
        != ref["Date"].tolist()[1:]
    ):

        raise ValueError(
            "Seances non consecutives."
        )

    print("[OK] Chronologie correcte.")

    # ========================================================
    # 5. Verification des 30 variables explicatives
    # ========================================================

    cols = raw.drop(
        columns=keys + ["Split", "Target"]
    ).columns.tolist()

    if len(cols) != 30 or X.columns.tolist() != cols:

        raise ValueError(
            "Verifier les colonnes et leur ordre dans load_xy."
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Variables manquantes ou infinies."
        )

    print("[OK] 501 lignes et 30 variables alignees.")

    print("\nListe des variables :")

    for i, col in enumerate(cols, start=1):
        print(f"{i}. {col}")

    # ========================================================
    # 6. Verification de la standardisation
    # ========================================================

    same = np.allclose(
        X,
        raw[cols],
        rtol=1e-8,
        atol=1e-12
    )

    print(
        "\nVariables identiques aux donnees originales :",
        same
    )

    if same:

        print("[OK] Variables originales utilisees.")

    else:

        print(
            "[INFO] Transformation des variables "
            "a examiner dans ml_common.py."
        )

    # ========================================================
    # 7. Reproduction des previsions Random Forest
    # ========================================================

    print("\n3. REPRODUCTION DES PREVISIONS RF")

    mu = np.asarray(
        model.predict(X)
    ).reshape(-1)

    expected_mu = ref["Prevision"].to_numpy()

    print(
        "Nombre de previsions :",
        len(mu)
    )

    print(
        "Ecart maximal :",
        np.max(np.abs(mu - expected_mu))
    )

    comparison = pd.DataFrame({

        "Date": ref["Date"],

        "Prevision_D05": expected_mu,

        "Prevision_recalculee": mu

    })

    print(
        comparison.head().to_string(index=False)
    )

    np.testing.assert_allclose(
        mu,
        expected_mu,
        rtol=1e-7,
        atol=1e-10
    )

    print("[OK] 501 previsions RF reproduites.")

    # ========================================================
    # 8. Chargement des parametres GARCH
    # ========================================================

    print("\n4. PARAMETRES GARCH(1,1)")

    params = pd.read_csv(
        folder / "parametres_train.csv"
    )

    selected = params.loc[

        (params["Modele"] == "random_forest")
        &
        (params["Risque"] == "GARCH(1,1)")

    ]

    if len(selected) != 1:

        raise ValueError(
            "Une seule ligne RF + GARCH est attendue."
        )

    p = selected.iloc[0]

    print("Omega :", p.Omega_pct2)
    print("Alpha :", p.Alpha)
    print("Beta :", p.Beta)
    print("Persistance :", p.Persistance)
    print("Nu :", p.Nu)

    # ========================================================
    # 9. Verification de la recursion GARCH
    # ========================================================

    print("\n5. REPRODUCTION DE LA VOLATILITE")

    sigma = ref["Sigma"].to_numpy()

    if (
        not np.isfinite(sigma).all()
        or (sigma <= 0).any()
    ):

        raise ValueError(
            "Sigma de reference invalide."
        )

    # Initialisation avec la premiere volatilite
    # de validation deja calculee dans le D05

    h = (100 * sigma[0]) ** 2

    returns = raw["IWM_Return_Current"].to_numpy()

    computed = []

    for i in range(1, len(mu)):

        # Erreur connue apres la cloture
        error = returns[i] - mu[i - 1]

        # Actualisation de la variance GARCH
        h = (
            p.Omega_pct2
            + p.Alpha * (100 * error) ** 2
            + p.Beta * h
        )

        # Conversion en volatilite decimale
        computed.append(
            np.sqrt(h) / 100
        )

    computed = np.array(computed)

    print(
        "Nombre de mises a jour GARCH :",
        len(computed)
    )

    print(
        "Ecart maximal Sigma :",
        np.max(np.abs(computed - sigma[1:]))
    )

    np.testing.assert_allclose(
        computed,
        sigma[1:],
        rtol=1e-7,
        atol=1e-10
    )

    print("[OK] 500 mises a jour GARCH reproduites.")

    # ========================================================
    # 10. Resume des verifications
    # ========================================================

    print("\n" + "=" * 65)
    print("RESUME DES VERIFICATIONS D08")
    print("=" * 65)

    print("Modele Random Forest : OK")

    print("Nombre de variables :", X.shape[1])

    print("Nombre de previsions RF :", len(mu))

    print("Mises a jour GARCH :", len(computed))

    print(
        "Derniere decision de validation :",
        ref["Date"].iloc[-1].date()
    )

    print(
        "Derniere echeance de validation :",
        ref["Target_Date"].iloc[-1].date()
    )

    print("\nToutes les verifications sont terminees.")


if __name__ == "__main__":
    main()