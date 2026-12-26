import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from src.backtest import OUTPUT

from src.strategy import (
    INITIAL_CAPITAL,
    ENTRY_THRESHOLD
)


# ============================================================
# D06 - Visualisation des resultats du backtesting
# B02 - IWM
# ============================================================

FIG = OUTPUT / "figures"

RF = "RF + GARCH"
BH = "Buy & Hold"

COLORS = [
    "#00796B",
    "#C45B17",
    "#64748B"
]

REGIMES = ["Low", "High"]


# ============================================================
# 1. Fonction de sauvegarde des figures
# ============================================================

def save(fig, name, title):

    fig.suptitle(
        "IWM • Validation 2023–2024 | " + title,
        fontweight="bold"
    )

    for ax in fig.axes:

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.savefig(
        FIG / f"{name}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure créée :", name)


# ============================================================
# 2. Fonction pour les diagrammes en barres
# ============================================================

def bars(table, name, title, unit):

    fig, ax = plt.subplots(
        figsize=(10, 5),
        constrained_layout=True
    )

    table.plot.bar(
        ax=ax,
        color=COLORS[:len(table.columns)],
        rot=0,
        width=0.72
    )

    ax.set_xlabel("")
    ax.set_ylabel(unit)

    ax.axhline(
        0,
        color="#475569",
        linewidth=0.8
    )

    ax.margins(y=0.24)

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False
    )

    # Affichage des valeurs sur les barres
    for group in ax.containers:

        ax.bar_label(
            group,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    save(fig, name, title)


# ============================================================
# 3. Chargement des resultats
# ============================================================

def main():

    FIG.mkdir(
        parents=True,
        exist_ok=True
    )

    journal = pd.read_csv(
        OUTPUT / "journal_costs_validation.csv",
        parse_dates=["Date", "Target_Date"]
    )

    costs = pd.read_csv(
        OUTPUT / "cost_sensitivity_validation.csv"
    )

    regimes = pd.read_csv(
        OUTPUT / "performance_by_regime_validation.csv"
    )

    # Selection du scenario normal
    normal = journal.loc[
        journal["Cost_x"] == 1
    ]

    # Selection de la strategie RF + GARCH
    rf = normal.loc[
        normal["Strategy"] == RF
    ].sort_values("Target_Date")

    # Verification des donnees
    if (
        len(rf) != 501
        or rf["Target_Date"].duplicated().any()
    ):
        raise ValueError(
            "Verifier le journal de validation."
        )

    # ========================================================
    # FIGURE 01 - Evolution du capital et drawdown
    # ========================================================

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 7),
        sharex=True,
        constrained_layout=True
    )

    for name, color in zip(
        [RF, BH, "Cash"],
        COLORS
    ):

        g = normal.loc[
            normal["Strategy"] == name
        ].sort_values("Target_Date")

        # Ajout du capital initial avant la premiere execution
        dates = [
            g["Date"].iloc[0],
            *g["Target_Date"]
        ]

        style = "--" if name == "Cash" else "-"

        # Courbe du capital
        axes[0].plot(
            dates,
            [INITIAL_CAPITAL, *g["Equity"]],
            style,
            color=color,
            label=name
        )

        # Courbe du drawdown
        axes[1].plot(
            dates,
            [0, *(100 * g["Drawdown"])],
            style,
            color=color
        )

    axes[0].legend(
        frameon=False,
        ncol=3
    )

    axes[0].set_ylabel("Capital net (USD)")

    axes[1].set_ylabel("Drawdown (%)")

    axes[1].xaxis.set_major_formatter(
        mdates.DateFormatter("%m/%Y")
    )

    save(
        fig,
        "01_capital_drawdown",
        "Capital et drawdown"
    )

    # ========================================================
    # FIGURE 02 - Achats, ventes et exposition
    # ========================================================

    fig, (a, b) = plt.subplots(
        2, 1,
        figsize=(11, 7),
        sharex=True,
        constrained_layout=True
    )

    t = rf["Target_Date"]

    # Prix d'ouverture de IWM
    a.plot(
        t,
        rf["Open_t1"],
        color=COLORS[2],
        linewidth=1,
        label="Ouverture IWM"
    )

    # Transactions reellement executees
    for trade, label, marker, color in [

        ("BUY", "Achat", "^", COLORS[0]),
        ("SELL", "Vente", "v", COLORS[1])

    ]:

        g = rf.loc[
            rf["Trade"] == trade
        ]

        a.scatter(
            g["Target_Date"],
            g["Open_t1"],
            marker=marker,
            s=55,
            color=color,
            label=label,
            zorder=3
        )

    a.set_ylabel("Prix (USD)")

    a.legend(
        frameon=False,
        ncol=3
    )

    # Exposition du portefeuille apres execution
    b.vlines(
        t,
        0,
        rf["Exposure_Open"] * 100,
        color=COLORS[0]
    )

    b.set_ylim(0, 105)

    b.set_ylabel("Exposition à l'ouverture (%)")

    b.xaxis.set_major_formatter(
        mdates.DateFormatter("%m/%Y")
    )

    save(
        fig,
        "02_transactions",
        "RF + GARCH • Exécutions et exposition"
    )

    # ========================================================
    # FIGURES 03 et 04 - Comparaison des regimes
    # ========================================================

    for col, name, title, unit in [

        (
            "Mean_Net_bps",
            "03_regimes",
            "Rendement net moyen",
            "Points de base par séance"
        ),

        (
            "Avg_Daily_Turnover_Pct",
            "04_turnover",
            "Turnover moyen",
            "% par séance"
        )

    ]:

        table = regimes.pivot(
            index="Regime",
            columns="Strategy",
            values=col
        )

        table = table.loc[
            REGIMES,
            [RF, BH]
        ]

        table.index = [
            "Low (323 séances)",
            "High (178 séances)"
        ]

        bars(
            table,
            name,
            title,
            unit
        )

    # ========================================================
    # FIGURE 05 - Sensibilite aux couts doubles
    # ========================================================

    total = costs.loc[
        costs["Regime"] == "Global"
    ]

    table = total.pivot(
        index="Strategy",
        columns="Cost_x",
        values="Cumulative_Return_Pct"
    )

    table = table.loc[
        [RF, BH, "Cash"],
        [1, 2]
    ]

    table.columns = [
        "Coûts normaux",
        "Coûts doublés"
    ]

    bars(
        table,
        "05_couts",
        "Sensibilité aux coûts",
        "Rendement cumulé (%)"
    )

    # ========================================================
    # FIGURE 06 - Decomposition des gains
    # ========================================================

    g = costs.loc[
        (costs["Strategy"] == RF)
        & (costs["Cost_x"] == 1)
    ]

    g = g.set_index("Regime").loc[REGIMES]

    table = g[
        [
            "Night_USD",
            "Intraday_USD",
            "Total_Cost_USD",
            "Net_Profit_USD"
        ]
    ].copy()

    # Representation negative des couts
    table["Total_Cost_USD"] *= -1

    table.columns = [
        "Nuit",
        "Séance",
        "Coûts déduits",
        "Résultat net"
    ]

    bars(
        table.T,
        "06_decomposition",
        "RF + GARCH • Origine des gains",
        "USD"
    )

    # ========================================================
    # FIGURE 07 - Exploitabilite des previsions
    # ========================================================

    values = {}

    for regime in REGIMES:

        g = rf.loc[
            rf["Regime"] == regime
        ]

        # Previsions superieures au seuil
        mask = (
            g["Prevision_simple"] > ENTRY_THRESHOLD
        )

        # Rendement reel entre ouverture et cloture
        intraday = (
            g["Close_t1"] / g["Open_t1"] - 1
        ) * 10000

        values[
            f"{regime} ({mask.sum()} sur {len(g)})"
        ] = [

            intraday[mask].mean(),

            intraday.mean()
        ]

    table = pd.DataFrame.from_dict(
        values,
        orient="index",
        columns=[
            "Prévision > 0,20 %",
            "Toutes les séances"
        ]
    )

    bars(
        table,
        "07_previsions",
        "Rendement brut de l'ouverture à la clôture",
        "Points de base par séance"
    )

    print("\nToutes les figures ont été générées.")

    print("Dossier :", FIG)


# ============================================================
# 4. Execution
# ============================================================

if __name__ == "__main__":
    main()