"""
Application Flask -- Mission B2 : Segmentation des Clients.

Utilite B2:
Comprendre les profils clients pour personnaliser les offres.
Regrouper les clients selon leur comportement d'achat.

Dataset attendu: B2.csv

Colonnes attendues:
- client_id
- total_purchases
- avg_order_value
- purchase_frequency
- returns_rate
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "B2.csv"

FEATURES = [
    "total_purchases",
    "avg_order_value",
    "purchase_frequency",
    "returns_rate",
]

LABELS_ORDERED = [
    "Client a risque",
    "Client moyen",
    "Bon client",
    "Client VIP",
]

ADVICE = {
    "Client a risque": "Client faible ou avec un taux de retour eleve. Action conseillee : analyser les retours et proposer une offre ciblee.",
    "Client moyen": "Client stable mais pas encore tres rentable. Action conseillee : encourager plus d'achats avec des promotions.",
    "Bon client": "Client rentable et actif. Action conseillee : proposer des produits complementaires.",
    "Client VIP": "Client tres important pour l'entreprise. Action conseillee : fidelisation, avantages premium et priorite service client.",
}


class ValidationError(Exception):
    pass


def validate_dataset(df: pd.DataFrame) -> None:
    required_columns = ["client_id", *FEATURES]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes dans B2.csv : {missing}")

    if df.empty:
        raise ValueError("B2.csv est vide.")

    if df[FEATURES].isna().any().any():
        raise ValueError("B2.csv contient des valeurs manquantes.")

    if len(df) < 4:
        raise ValueError("B2.csv doit contenir au moins 4 clients pour creer 4 segments.")

    if not ((df["returns_rate"] >= 0) & (df["returns_rate"] <= 1)).all():
        raise ValueError("returns_rate doit etre entre 0 et 1.")


def normalize_column(series: pd.Series) -> pd.Series:
    minimum = float(series.min())
    maximum = float(series.max())

    if maximum == minimum:
        return pd.Series(1.0, index=series.index)

    return (series - minimum) / (maximum - minimum)


def build_segment_names(profile_df: pd.DataFrame) -> dict[int, str]:
    score = (
        normalize_column(profile_df["total_purchases"]) * 0.35
        + normalize_column(profile_df["avg_order_value"]) * 0.25
        + normalize_column(profile_df["purchase_frequency"]) * 0.25
        + (1 - normalize_column(profile_df["returns_rate"])) * 0.15
    )

    ranked_clusters = score.sort_values().index.tolist()

    return {
        int(cluster_id): LABELS_ORDERED[position]
        for position, cluster_id in enumerate(ranked_clusters)
    }


def train_model() -> tuple[Any, dict[int, dict[str, Any]], dict[str, Any]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError("B2.csv introuvable. Mettez B2.csv dans le meme dossier que app_b2.py.")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    validate_dataset(df)

    X = df[FEATURES].astype(float)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10)),
        ]
    )

    model.fit(X)

    df_with_clusters = df.copy()
    df_with_clusters["cluster"] = model.predict(X)

    profile_df = df_with_clusters.groupby("cluster")[FEATURES].mean()
    segment_names = build_segment_names(profile_df)

    segments = {}

    for cluster_id, row in profile_df.iterrows():
        label = segment_names[int(cluster_id)]

        segments[int(cluster_id)] = {
            "label": label,
            "advice": ADVICE[label],
            "profile": {
                "total_purchases": round(float(row["total_purchases"]), 2),
                "avg_order_value": round(float(row["avg_order_value"]), 2),
                "purchase_frequency": round(float(row["purchase_frequency"]), 2),
                "returns_rate": round(float(row["returns_rate"]), 4),
            },
        }

    summary = {
        "rows": int(len(df)),
        "feature_stats": {
            feature: {
                "min": float(df[feature].min()),
                "max": float(df[feature].max()),
                "mean": float(df[feature].mean()),
            }
            for feature in FEATURES
        },
    }

    return model, segments, summary


def parse_float(form: dict[str, Any], field: str) -> float:
    value = str(form.get(field, "")).strip()

    if value == "":
        raise ValidationError(f"Champ manquant : {field}")

    try:
        return float(value)
    except ValueError as exc:
        raise ValidationError(f"{field} doit etre un nombre.") from exc


def parse_form(form: dict[str, Any]) -> dict[str, float]:
    payload = {
        "total_purchases": parse_float(form, "total_purchases"),
        "avg_order_value": parse_float(form, "avg_order_value"),
        "purchase_frequency": parse_float(form, "purchase_frequency"),
        "returns_rate": parse_float(form, "returns_rate"),
    }

    if payload["total_purchases"] < 0:
        raise ValidationError("total_purchases doit etre positif.")

    if payload["avg_order_value"] < 0:
        raise ValidationError("avg_order_value doit etre positif.")

    if payload["purchase_frequency"] < 0:
        raise ValidationError("purchase_frequency doit etre positif.")

    if not (0 <= payload["returns_rate"] <= 1):
        raise ValidationError("returns_rate doit etre entre 0 et 1. Exemple : 0.20 pour 20%.")

    return payload


def safe_normalize(value: float, minimum: float, maximum: float) -> float:
    if maximum == minimum:
        return 1.0

    normalized = (value - minimum) / (maximum - minimum)
    return max(0.0, min(1.0, normalized))


def calculate_business_score(payload: dict[str, float]) -> float:
    stats = summary["feature_stats"]

    purchases_score = safe_normalize(
        payload["total_purchases"],
        stats["total_purchases"]["min"],
        stats["total_purchases"]["max"],
    )

    avg_order_score = safe_normalize(
        payload["avg_order_value"],
        stats["avg_order_value"]["min"],
        stats["avg_order_value"]["max"],
    )

    frequency_score = safe_normalize(
        payload["purchase_frequency"],
        stats["purchase_frequency"]["min"],
        stats["purchase_frequency"]["max"],
    )

    returns_score = 1 - safe_normalize(
        payload["returns_rate"],
        stats["returns_rate"]["min"],
        stats["returns_rate"]["max"],
    )

    score = (
        purchases_score * 0.35
        + avg_order_score * 0.25
        + frequency_score * 0.25
        + returns_score * 0.15
    ) * 100

    return round(score, 2)


def predict_customer_segment(payload: dict[str, float]) -> dict[str, Any]:
    features_df = pd.DataFrame([payload])[FEATURES]

    cluster = int(model.predict(features_df)[0])
    segment_info = segments[cluster]

    return {
        "cluster": cluster,
        "label": segment_info["label"],
        "advice": segment_info["advice"],
        "business_score": calculate_business_score(payload),
        "cluster_profile": segment_info["profile"],
        "input_values": payload,
    }


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"

model, segments, summary = train_model()


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "result": None,
        "error_message": None,
        "form_values": {
            "total_purchases": "50000",
            "avg_order_value": "2500",
            "purchase_frequency": "50",
            "returns_rate": "0.20",
        },
        "summary": summary,
    }

    if request.method == "POST":
        context["form_values"] = request.form.to_dict()

        try:
            payload = parse_form(request.form.to_dict())
            context["result"] = predict_customer_segment(payload)

        except ValidationError as exc:
            context["error_message"] = str(exc)

        except Exception:
            logging.exception("Erreur de prediction inattendue")
            context["error_message"] = "Une erreur inattendue est survenue."

    return render_template("index_b2.html", **context)


@app.route("/predict", methods=["POST"])
def predict_api():
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        payload = parse_form(data)
        return jsonify(predict_customer_segment(payload))

    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logging.exception("Erreur API inattendue")
        return jsonify({"error": "Une erreur inattendue est survenue."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)