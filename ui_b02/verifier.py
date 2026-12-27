"""Depuis la racine, exécuter python -m ui_b02.verifier pour tester la démo."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def verifier(app, texte):
    assert not app.exception and not app.error, (app.exception, app.error)
    contenu = " ".join(str(el.value) for el in [*app.get("html"), *app.markdown])
    assert texte in contenu, contenu[:650]


def main():
    racine = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(racine / "app.py"), default_timeout=30).run()
    verifier(app, "502 séances")
    for graphe in app.selectbox[0].options:
        app.selectbox[0].select(graphe).run()
        verifier(app, "502 séances")
    for page, repere in [
        ("Modèles", "501 prévisions"),
        ("Risque", "21 / 501"),
        ("Stratégie", "Variation +409 parts"),
        ("Backtest", "+3,87 %"),
        ("Paper trading", "Capital virtuel"),
    ]:
        next(btn for btn in app.button if btn.label == page).click().run()
        verifier(app, repere)
        if page == "Risque":
            app.radio[0].set_value(99).run()
            verifier(app, "6 / 501")
        if page == "Stratégie":
            verifier(app, "823,41 USD")
            for signal in ("BUY", "REDUCE", "SELL", "CASH", "HOLD"):
                app.selectbox[0].select(signal).run()
                verifier(app, f">{signal}<")
        if page == "Backtest":
            app.radio[0].set_value(2).run()
            verifier(app, "+0,98 %")
    print("OK · Six vues, quatre graphiques de marché, deux seuils VaR et deux scénarios de coûts.")


if __name__ == "__main__":
    main()
