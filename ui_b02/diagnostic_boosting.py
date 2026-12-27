"""Lecture des courbes déjà calculées. Aucune sélection de modèle sur Validation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Diagnostic:
    etape: int
    total: int
    debut: float
    minimum: float
    fin: float
    train_min: float
    train_fin: float

    @property
    def hausse_relative(self):
        """Pourcentage de hausse finale par rapport à la meilleure erreur observée."""
        if self.minimum == 0:
            return None
        return 100 * (self.fin - self.minimum) / self.minimum

    @property
    def message(self):
        if self.fin == self.minimum:
            if self.etape == self.total:
                return "Le modèle complet atteint le minimum de validation à la dernière étape."
            return "Le modèle complet retrouve le minimum de validation atteint plus tôt."
        if self.train_fin < self.train_min:
            return (
                "Surapprentissage possible. Entre le minimum de validation et la dernière étape, "
                "l’erreur baisse sur Train et augmente en validation."
            )
        return (
            "L’erreur de validation remonte après son minimum. Sur le même intervalle, "
            "l’erreur sur Train ne diminue pas. Ces valeurs seules ne permettent pas de conclure à un surapprentissage."
        )


def diagnostiquer(courbe, mesure):
    """Retenir le premier minimum exact, en incluant l’étape 0 et avant tout arrondi."""
    if mesure not in ("MAE", "RMSE"):
        raise ValueError("Choisis MAE ou RMSE.")
    if courbe.empty or not np.array_equal(courbe["Arbres"].to_numpy(), np.arange(len(courbe))):
        raise ValueError("Les étapes doivent aller de 0 au dernier arbre sans interruption.")
    train = courbe[mesure + "_Train"].to_numpy(dtype=float)
    val = courbe[mesure + "_Validation"].to_numpy(dtype=float)
    if any(not np.isfinite(y).all() or np.any(y < 0) for y in (train, val)):
        raise ValueError("Les erreurs doivent être finies et positives ou nulles.")
    k = int(np.argmin(val))
    return Diagnostic(
        k,
        len(val) - 1,
        float(val[0]),
        float(val[k]),
        float(val[-1]),
        float(train[k]),
        float(train[-1]),
    )
