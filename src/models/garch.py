
import numpy as np
from arch import arch_model


def fit_garch(residuals, p=1, q=1, distribution="t"):
    """
    Estime un modèle GARCH(p,q) sur les résidus du modèle ARIMA.

    Les résidus sont multipliés par 100 pour faciliter
    la stabilité numérique de l'estimation.

    mean='Zero' : la moyenne conditionnelle est déjà
    modélisée par ARIMA.
    """

    residuals = np.asarray(residuals, dtype=float)

    if not np.isfinite(residuals).all():
        raise ValueError("Les résidus contiennent des valeurs invalides.")

    if len(residuals) < 100:
        raise ValueError("Nombre insuffisant d'observations.")

    # Conversion des résidus en pourcentage
    residuals_percent = residuals * 100

    # Estimation du modèle GARCH
    model = arch_model(
        residuals_percent,
        mean="Zero",
        vol="GARCH",
        p=p,
        q=q,
        dist=distribution,
        rescale=False
    )

    fitted_model = model.fit(
        disp="off",
        show_warning=False
    )

    return fitted_model