"""
Application Flask -- Mission B1 : Prediction des Ventes MENSUELLES.

L'utilisateur choisit :
  - un produit (Laptop, Tablet, Phone, Monitor, Mouse, Keyboard)
  - un mois cible (annee + mois)

Le modele predit le TOTAL des ventes de ce produit pour ce mois,
en utilisant les ventes / quantites / prix des 3 mois precedents
(lag features) extraits automatiquement de l'historique B1.csv.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sales_model.pkl"
COLUMNS_PATH = BASE_DIR / "model_columns.pkl"
ENCODER_PATH = BASE_DIR / "product_encoder.pkl"
HISTORY_PATH = BASE_DIR / "monthly_history.pkl"


class ValidationError(Exception):
    """Erreur de saisie utilisateur."""


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"

model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)
product_encoder = joblib.load(ENCODER_PATH)
history: pd.DataFrame = joblib.load(HISTORY_PATH)

PRODUCTS = list(product_encoder.classes_)
HISTORY_MIN = history["date"].min()
HISTORY_MAX = history["date"].max()


def parse_form(form: dict[str, Any]) -> dict[str, Any]:
    required = ["product", "year", "month"]
    missing = [f for f in required if not str(form.get(f, "")).strip()]
    if missing:
        raise ValidationError(f"Champs manquants : {', '.join(missing)}")

    product = form["product"].strip()
    if product not in PRODUCTS:
        raise ValidationError(
            f"Produit inconnu. Choix valides : {', '.join(PRODUCTS)}"
        )

    try:
        year = int(form["year"])
        month = int(form["month"])
    except (TypeError, ValueError) as exc:
        raise ValidationError("Annee et mois doivent etre des entiers.") from exc

    if not (1 <= month <= 12):
        raise ValidationError("Le mois doit etre compris entre 1 et 12.")

    try:
        target_date = pd.Timestamp(year=year, month=month, day=1)
    except ValueError as exc:
        raise ValidationError(f"Date invalide : {exc}") from exc

    return {"product": product, "target_date": target_date}


def build_features(product: str, target_date: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    prod_history = (
        history[(history["product"] == product) & (history["date"] < target_date)]
        .sort_values("date")
    )
    if len(prod_history) < 3:
        raise ValidationError(
            f"Historique insuffisant pour {product} avant {target_date.strftime('%Y-%m')}. "
            f"Il faut au moins 3 mois anterieurs."
        )

    last3 = prod_history.tail(3).reset_index(drop=True)
    row = {
        "year": target_date.year,
        "month": target_date.month,
        "quarter": (target_date.month - 1) // 3 + 1,
        "product_enc": int(product_encoder.transform([product])[0]),
        "lag_1_ventes": float(last3.loc[2, "ventes_mois"]),
        "lag_2_ventes": float(last3.loc[1, "ventes_mois"]),
        "lag_3_ventes": float(last3.loc[0, "ventes_mois"]),
        "roll_3_ventes": float(last3["ventes_mois"].mean()),
        "lag_1_qty": float(last3.loc[2, "qty_mois"]),
        "lag_2_qty": float(last3.loc[1, "qty_mois"]),
        "lag_1_prix": float(last3.loc[2, "prix_moyen"]),
        "lag_2_prix": float(last3.loc[1, "prix_moyen"]),
    }
    df = pd.DataFrame([row])[model_columns]
    return df, last3


def predict_monthly_sales(product: str, target_date: pd.Timestamp) -> dict[str, Any]:
    features_df, last3 = build_features(product, target_date)
    prediction = float(model.predict(features_df)[0])
    prediction = max(prediction, 0.0)

    actual_row = history[
        (history["product"] == product) & (history["date"] == target_date)
    ]
    actual = float(actual_row["ventes_mois"].iloc[0]) if not actual_row.empty else None

    return {
        "prediction": round(prediction, 2),
        "actual": round(actual, 2) if actual is not None else None,
        "diff": round(prediction - actual, 2) if actual is not None else None,
        "history_used": [
            {
                "date": d.strftime("%Y-%m"),
                "ventes": round(float(v), 2),
                "qty": int(q),
                "prix_moyen": round(float(p), 2),
            }
            for d, v, q, p in zip(
                last3["date"], last3["ventes_mois"],
                last3["qty_mois"], last3["prix_moyen"],
            )
        ],
    }


@app.route("/", methods=["GET", "POST"])
def index():
    context: dict[str, Any] = {
        "result": None,
        "actual": None,
        "diff": None,
        "history_used": [],
        "target_label": None,
        "error_message": None,
        "form_values": {},
        "products": PRODUCTS,
        "history_min": HISTORY_MIN.strftime("%Y-%m"),
        "history_max": HISTORY_MAX.strftime("%Y-%m"),
    }

    if request.method == "POST":
        context["form_values"] = request.form.to_dict()
        try:
            payload = parse_form(request.form.to_dict())
            output = predict_monthly_sales(payload["product"], payload["target_date"])
            context["result"] = output["prediction"]
            context["actual"] = output["actual"]
            context["diff"] = output["diff"]
            context["history_used"] = output["history_used"]
            context["target_label"] = (
                f"{payload['product']} -- {payload['target_date'].strftime('%Y-%m')}"
            )
        except ValidationError as exc:
            context["error_message"] = str(exc)
        except Exception:
            logging.exception("Erreur de prediction inattendue")
            context["error_message"] = "Une erreur inattendue est survenue."

    return render_template("index.html", **context)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
