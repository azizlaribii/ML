"""
Application Flask -- Mission B3 : Stockout Risk & Reorder Recommendation.

Utilite B3:
Prevoir le risque de rupture de stock.
Recommander une quantite de reapprovisionnement.

Dataset attendu: B3.csv

Colonnes attendues:
- date
- item
- sold_quantity
- current_stock
- lead_time_days
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "B3.csv"

REQUIRED_COLUMNS = [
    "date",
    "item",
    "sold_quantity",
    "current_stock",
    "lead_time_days",
]


class ValidationError(Exception):
    pass


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError("B3.csv introuvable. Mettez B3.csv dans le meme dossier que app_b3.py.")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans B3.csv : {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sold_quantity"] = pd.to_numeric(df["sold_quantity"], errors="coerce")
    df["current_stock"] = pd.to_numeric(df["current_stock"], errors="coerce")
    df["lead_time_days"] = pd.to_numeric(df["lead_time_days"], errors="coerce")

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("B3.csv contient des valeurs invalides ou manquantes.")

    if (df["sold_quantity"] < 0).any():
        raise ValueError("sold_quantity doit etre positif.")

    if (df["current_stock"] < 0).any():
        raise ValueError("current_stock doit etre positif.")

    if (df["lead_time_days"] <= 0).any():
        raise ValueError("lead_time_days doit etre superieur a 0.")

    return df


def build_item_stats(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    stats = {}

    for item in sorted(df["item"].unique()):
        item_df = df[df["item"] == item].copy()
        item_df = item_df.sort_values("date")

        daily_sales = (
            item_df.groupby("date")["sold_quantity"]
            .sum()
            .sort_index()
            .asfreq("D", fill_value=0)
        )

        last_30_avg = float(daily_sales.tail(30).mean())
        last_90_avg = float(daily_sales.tail(90).mean())
        global_avg = float(daily_sales.mean())

        blended_daily_demand = (last_90_avg * 0.7) + (global_avg * 0.3)

        latest_row = item_df.iloc[-1]

        stats[item] = {
            "latest_stock": int(latest_row["current_stock"]),
            "median_lead_time": int(round(float(item_df["lead_time_days"].median()))),
            "avg_daily_demand": round(global_avg, 2),
            "last_30_daily_demand": round(last_30_avg, 2),
            "last_90_daily_demand": round(last_90_avg, 2),
            "blended_daily_demand": round(blended_daily_demand, 2),
            "max_daily_sales": int(daily_sales.max()),
            "total_sold": int(daily_sales.sum()),
            "history_rows": int(len(item_df)),
        }

    return stats


df_history = load_dataset()
ITEMS = sorted(df_history["item"].unique())
ITEM_STATS = build_item_stats(df_history)
HISTORY_MIN = df_history["date"].min()
HISTORY_MAX = df_history["date"].max()


def parse_float(form: dict[str, Any], field: str) -> float:
    value = str(form.get(field, "")).strip()

    if value == "":
        raise ValidationError(f"Champ manquant : {field}")

    value = value.replace(",", ".")

    try:
        return float(value)
    except ValueError as exc:
        raise ValidationError(f"{field} doit etre un nombre.") from exc


def parse_form(form: dict[str, Any]) -> dict[str, Any]:
    item = str(form.get("item", "")).strip()

    if not item:
        raise ValidationError("Choisissez un produit.")

    if item not in ITEMS:
        raise ValidationError(f"Produit inconnu. Choix valides : {', '.join(ITEMS)}")

    current_stock = parse_float(form, "current_stock")
    lead_time_days = parse_float(form, "lead_time_days")
    coverage_days = parse_float(form, "coverage_days")

    if current_stock < 0:
        raise ValidationError("current_stock doit etre positif.")

    if lead_time_days <= 0:
        raise ValidationError("lead_time_days doit etre superieur a 0.")

    if coverage_days <= 0:
        raise ValidationError("coverage_days doit etre superieur a 0.")

    return {
        "item": item,
        "current_stock": current_stock,
        "lead_time_days": lead_time_days,
        "coverage_days": coverage_days,
    }


def predict_stockout(payload: dict[str, Any]) -> dict[str, Any]:
    item = payload["item"]
    current_stock = float(payload["current_stock"])
    lead_time_days = float(payload["lead_time_days"])
    coverage_days = float(payload["coverage_days"])

    item_stats = ITEM_STATS[item]
    daily_demand = float(item_stats["blended_daily_demand"])

    if daily_demand <= 0:
        days_until_stockout = None
        demand_during_lead_time = 0
        reorder_point = 0
        recommended_order = 0
        risk_label = "Risque faible"
        risk_class = "low"
        explanation = "Aucune demande historique suffisante pour ce produit."
    else:
        days_until_stockout = current_stock / daily_demand
        demand_during_lead_time = daily_demand * lead_time_days

        safety_factor = 1.25
        reorder_point = demand_during_lead_time * safety_factor

        target_stock = daily_demand * (coverage_days + lead_time_days) * safety_factor
        recommended_order = max(0, target_stock - current_stock)

        if current_stock <= demand_during_lead_time:
            risk_label = "Risque eleve"
            risk_class = "high"
            explanation = "Le stock actuel peut etre insuffisant pendant le delai de livraison."
        elif days_until_stockout <= lead_time_days + 7:
            risk_label = "Risque moyen"
            risk_class = "medium"
            explanation = "Le stock est encore disponible, mais il faut anticiper le reapprovisionnement."
        else:
            risk_label = "Risque faible"
            risk_class = "low"
            explanation = "Le stock actuel couvre la demande estimee pour une periode suffisante."

    return {
        "item": item,
        "risk_label": risk_label,
        "risk_class": risk_class,
        "explanation": explanation,
        "daily_demand": round(daily_demand, 2),
        "current_stock": round(current_stock, 2),
        "lead_time_days": round(lead_time_days, 2),
        "coverage_days": round(coverage_days, 2),
        "days_until_stockout": round(days_until_stockout, 2) if days_until_stockout is not None else None,
        "demand_during_lead_time": round(demand_during_lead_time, 2),
        "reorder_point": math.ceil(reorder_point),
        "recommended_order": math.ceil(recommended_order),
        "item_stats": item_stats,
    }


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"


@app.route("/", methods=["GET", "POST"])
def index():
    default_item = ITEMS[0]
    default_stats = ITEM_STATS[default_item]

    context = {
        "result": None,
        "error_message": None,
        "items": ITEMS,
        "history_min": HISTORY_MIN.strftime("%Y-%m-%d"),
        "history_max": HISTORY_MAX.strftime("%Y-%m-%d"),
        "form_values": {
            "item": default_item,
            "current_stock": str(default_stats["latest_stock"]),
            "lead_time_days": str(default_stats["median_lead_time"]),
            "coverage_days": "30",
        },
    }

    if request.method == "POST":
        context["form_values"] = request.form.to_dict()

        try:
            payload = parse_form(request.form.to_dict())
            context["result"] = predict_stockout(payload)

        except ValidationError as exc:
            context["error_message"] = str(exc)

        except Exception:
            logging.exception("Erreur inattendue")
            context["error_message"] = "Une erreur inattendue est survenue."

    return render_template("index_b3.html", **context)


@app.route("/predict", methods=["POST"])
def predict_api():
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        payload = parse_form(data)
        return jsonify(predict_stockout(payload))

    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logging.exception("Erreur API inattendue")
        return jsonify({"error": "Une erreur inattendue est survenue."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)