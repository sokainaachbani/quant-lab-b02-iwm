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
        if page == "Modèles":
            app.radio(key="groupe_b02").set_value("Arbres").run()
            next(btn for btn in app.button if btn.label == "Entraîner Random Forest").click().run()
            verifier(app, "1 essai")
            assert any("Prévisions conformes" in c.value for c in app.caption)
            app.radio(key="zone_b02").set_value("Benchmark").run()
            verifier(app, "0,009933")
        if page == "Risque":
            app.radio[0].set_value(99).run()
            verifier(app, "6 / 501")
            app.segmented_control(key="risque_vue").set_value("Modèles de volatilité").run()
            verifier(app, "α + β")
        if page == "Stratégie":
            verifier(app, "823,41 USD")
            for signal in ("BUY", "REDUCE", "SELL", "CASH", "HOLD"):
                app.selectbox[0].select(signal).run()
                verifier(app, f">{signal}<")
        if page == "Backtest":
            app.radio[0].set_value(2).run()
            verifier(app, "+0,98 %")
            app.segmented_control(key="bt_nav").set_value("Autre modèle").run()
            app.selectbox(key="modele_portefeuille").select("Random Forest · essai D05").run()
            verifier(app, "+0,98 %")
        if page == "Paper trading":
            next(btn for btn in app.button if btn.label == "Séance suivante").click().run()
            verifier(app, "Capital virtuel")
            assert app.slider(key="rejeu_b02").value == 6
            app.segmented_control(key="mode_paper").set_value("Suivi officiel D08").run()
            verifier(app, "B02-D08-v1")
    print("OK · Six vues, quatre graphiques, essai RF, GARCH, deux VaR, deux coûts et rejeu.")


if __name__ == "__main__":
    main()
