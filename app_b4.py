"""
Application Flask -- Mission B4 : Recommandation de Promotions Ciblees.

Objectif:
Augmenter les ventes via des promotions ciblees.

Le systeme analyse:
- les ventes historiques par produit
- le chiffre d'affaires
- la tendance recente
- le prix moyen
- les frais de livraison
- la categorie produit

Puis il recommande la meilleure promotion:
- remise faible
- remise moyenne
- remise forte
- livraison gratuite
- bundle / offre pack
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent

ORDERS_PATH = BASE_DIR / "olist_orders_dataset.csv"
ITEMS_PATH = BASE_DIR / "olist_order_items_dataset.csv"
PRODUCTS_PATH = BASE_DIR / "olist_products_dataset.csv"

ALL_CATEGORIES = "__ALL__"

OBJECTIVES = {
    "increase_sales": "Augmenter les ventes",
    "clear_slow_products": "Booster les produits faibles",
    "profitability": "Garder la rentabilite",
}

BUDGETS = {
    "low": "Budget faible",
    "medium": "Budget moyen",
    "high": "Budget eleve",
}


class ValidationError(Exception):
    pass


def check_files() -> None:
    missing = []

    for path in [ORDERS_PATH, ITEMS_PATH, PRODUCTS_PATH]:
        if not path.exists():
            missing.append(path.name)

    if missing:
        raise FileNotFoundError(
            "Fichiers manquants : "
            + ", ".join(missing)
            + ". Mettez les 3 fichiers CSV dans le meme dossier que app_b4.py."
        )


def load_data() -> pd.DataFrame:
    check_files()

    orders = pd.read_csv(ORDERS_PATH)
    items = pd.read_csv(ITEMS_PATH)
    products = pd.read_csv(PRODUCTS_PATH)

    orders.columns = orders.columns.str.strip()
    items.columns = items.columns.str.strip()
    products.columns = products.columns.str.strip()

    required_orders = [
        "order_id",
        "order_status",
        "order_purchase_timestamp",
    ]

    required_items = [
        "order_id",
        "order_item_id",
        "product_id",
        "price",
        "freight_value",
    ]

    required_products = [
        "product_id",
        "product_category_name",
    ]

    for col in required_orders:
        if col not in orders.columns:
            raise ValueError(f"Colonne manquante dans olist_orders_dataset.csv : {col}")

    for col in required_items:
        if col not in items.columns:
            raise ValueError(f"Colonne manquante dans olist_order_items_dataset.csv : {col}")

    for col in required_products:
        if col not in products.columns:
            raise ValueError(f"Colonne manquante dans olist_products_dataset.csv : {col}")

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce",
    )

    df = items.merge(orders, on="order_id", how="inner")
    df = df.merge(products, on="product_id", how="left")

    df = df[df["order_status"] == "delivered"].copy()

    df["product_category_name"] = df["product_category_name"].fillna("unknown")

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["freight_value"] = pd.to_numeric(df["freight_value"], errors="coerce")

    df = df.dropna(
        subset=[
            "order_purchase_timestamp",
            "product_id",
            "product_category_name",
            "price",
            "freight_value",
        ]
    )

    df = df[df["price"] >= 0]
    df = df[df["freight_value"] >= 0]

    return df


def safe_minmax(series: pd.Series) -> pd.Series:
    minimum = float(series.min())
    maximum = float(series.max())

    if maximum == minimum:
        return pd.Series(0.5, index=series.index)

    return (series - minimum) / (maximum - minimum)


def build_product_stats(df: pd.DataFrame) -> pd.DataFrame:
    max_date = df["order_purchase_timestamp"].max()

    recent_start = max_date - pd.Timedelta(days=30)
    previous_start = max_date - pd.Timedelta(days=60)

    base_stats = (
        df.groupby(["product_id", "product_category_name"])
        .agg(
            total_quantity=("order_item_id", "count"),
            total_revenue=("price", "sum"),
            total_freight=("freight_value", "sum"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
            orders_count=("order_id", "nunique"),
            first_sale=("order_purchase_timestamp", "min"),
            last_sale=("order_purchase_timestamp", "max"),
        )
        .reset_index()
    )

    recent_sales = (
        df[df["order_purchase_timestamp"] >= recent_start]
        .groupby("product_id")["order_item_id"]
        .count()
        .rename("recent_30_quantity")
    )

    previous_sales = (
        df[
            (df["order_purchase_timestamp"] >= previous_start)
            & (df["order_purchase_timestamp"] < recent_start)
        ]
        .groupby("product_id")["order_item_id"]
        .count()
        .rename("previous_30_quantity")
    )

    stats = base_stats.merge(recent_sales, on="product_id", how="left")
    stats = stats.merge(previous_sales, on="product_id", how="left")

    stats["recent_30_quantity"] = stats["recent_30_quantity"].fillna(0)
    stats["previous_30_quantity"] = stats["previous_30_quantity"].fillna(0)

    def calculate_trend(row: pd.Series) -> float:
        previous = float(row["previous_30_quantity"])
        recent = float(row["recent_30_quantity"])

        if previous == 0 and recent == 0:
            return 0.0

        if previous == 0 and recent > 0:
            return 100.0

        return ((recent - previous) / previous) * 100

    stats["trend_percent"] = stats.apply(calculate_trend, axis=1)
    stats["days_since_last_sale"] = (max_date - stats["last_sale"]).dt.days
    stats["freight_ratio"] = stats["avg_freight"] / (stats["avg_price"] + 0.01)

    revenue_score = safe_minmax(stats["total_revenue"])
    recency_score = safe_minmax(stats["days_since_last_sale"])
    low_recent_score = 1 - safe_minmax(stats["recent_30_quantity"])
    freight_score = safe_minmax(stats["freight_ratio"])

    decline_score = stats["trend_percent"].apply(
        lambda value: min(abs(value), 100) / 100 if value < 0 else 0
    )

    stats["priority_score"] = (
        low_recent_score * 30
        + decline_score * 25
        + freight_score * 20
        + recency_score * 15
        + revenue_score * 10
    )

    stats["priority_score"] = stats["priority_score"].round(2)

    return stats


def recommend_promotion(row: pd.Series, objective: str, budget: str) -> tuple[str, str, str]:
    recent_qty = float(row["recent_30_quantity"])
    previous_qty = float(row["previous_30_quantity"])
    trend = float(row["trend_percent"])
    freight_ratio = float(row["freight_ratio"])
    total_qty = float(row["total_quantity"])
    days_since_last_sale = float(row["days_since_last_sale"])

    if budget == "low":
        low_discount = "5%"
        medium_discount = "10%"
        high_discount = "15%"
    elif budget == "medium":
        low_discount = "10%"
        medium_discount = "15%"
        high_discount = "20%"
    else:
        low_discount = "15%"
        medium_discount = "20%"
        high_discount = "30%"

    if objective == "profitability":
        if freight_ratio >= 0.35:
            return (
                "Livraison gratuite ciblee",
                "Risque cout livraison eleve",
                "Les frais de livraison sont eleves par rapport au prix. Une livraison gratuite ciblee peut augmenter la conversion sans trop baisser le prix."
            )

        if total_qty >= 20 and trend >= 0:
            return (
                f"Petite remise {low_discount} ou bundle",
                "Produit rentable",
                "Le produit se vend deja. Il vaut mieux appliquer une petite promotion pour garder la marge."
            )

        return (
            f"Remise limitee {low_discount}",
            "Rentabilite controlee",
            "Promotion faible pour tester la reaction du marche sans perdre beaucoup de marge."
        )

    if objective == "clear_slow_products":
        if recent_qty == 0 or days_since_last_sale > 60:
            return (
                f"Remise forte {high_discount}",
                "Produit dormant",
                "Le produit ne se vend presque plus. Une remise forte peut relancer l'interet."
            )

        if trend < -30:
            return (
                f"Remise moyenne {medium_discount}",
                "Ventes en baisse",
                "Les ventes recentes baissent. Une promotion moyenne peut relancer la demande."
            )

        return (
            f"Remise test {low_discount}",
            "Produit a surveiller",
            "Le produit n'est pas critique, mais une petite promotion peut aider a augmenter les ventes."
        )

    if objective == "increase_sales":
        if recent_qty == 0 and total_qty >= 5:
            return (
                f"Remise forte {high_discount}",
                "Fort besoin de relance",
                "Le produit avait un historique de vente mais ne se vend plus recemment."
            )

        if trend < -20:
            return (
                f"Remise moyenne {medium_discount}",
                "Baisse des ventes",
                "La tendance recente est negative. Une promotion ciblee peut recuperer les ventes."
            )

        if freight_ratio >= 0.35:
            return (
                "Livraison gratuite",
                "Frais de livraison eleves",
                "Le client peut abandonner a cause du cout de livraison. La livraison gratuite peut aider."
            )

        if recent_qty > previous_qty and total_qty >= 20:
            return (
                f"Petite remise {low_discount} + mise en avant",
                "Produit populaire",
                "Le produit performe deja. Une petite promotion peut augmenter encore les ventes."
            )

        return (
            f"Remise simple {medium_discount}",
            "Opportunite de vente",
            "Promotion standard pour ameliorer l'attractivite du produit."
        )

    return (
        f"Remise simple {medium_discount}",
        "Recommandation standard",
        "Promotion standard basee sur les performances historiques."
    )


def prepare_recommendations(
    product_stats: pd.DataFrame,
    category: str,
    objective: str,
    budget: str,
    top_n: int,
) -> list[dict[str, Any]]:
    if category == ALL_CATEGORIES:
        filtered = product_stats.copy()
    else:
        filtered = product_stats[product_stats["product_category_name"] == category].copy()

    if filtered.empty:
        raise ValidationError("Aucun produit trouve pour cette categorie.")

    filtered = filtered.sort_values("priority_score", ascending=False).head(top_n)

    recommendations = []

    for _, row in filtered.iterrows():
        promo, reason, explanation = recommend_promotion(row, objective, budget)

        recommendations.append(
            {
                "product_id": str(row["product_id"]),
                "category": str(row["product_category_name"]),
                "promotion": promo,
                "reason": reason,
                "explanation": explanation,
                "priority_score": round(float(row["priority_score"]), 2),
                "total_quantity": int(row["total_quantity"]),
                "orders_count": int(row["orders_count"]),
                "total_revenue": round(float(row["total_revenue"]), 2),
                "avg_price": round(float(row["avg_price"]), 2),
                "avg_freight": round(float(row["avg_freight"]), 2),
                "recent_30_quantity": int(row["recent_30_quantity"]),
                "previous_30_quantity": int(row["previous_30_quantity"]),
                "trend_percent": round(float(row["trend_percent"]), 2),
                "days_since_last_sale": int(row["days_since_last_sale"]),
            }
        )

    return recommendations


def parse_form(form: dict[str, Any]) -> dict[str, Any]:
    category = str(form.get("category", ALL_CATEGORIES)).strip()
    objective = str(form.get("objective", "increase_sales")).strip()
    budget = str(form.get("budget", "medium")).strip()

    try:
        top_n = int(form.get("top_n", 10))
    except ValueError as exc:
        raise ValidationError("top_n doit etre un nombre.") from exc

    if category != ALL_CATEGORIES and category not in CATEGORIES:
        raise ValidationError("Categorie inconnue.")

    if objective not in OBJECTIVES:
        raise ValidationError("Objectif inconnu.")

    if budget not in BUDGETS:
        raise ValidationError("Budget inconnu.")

    if not (1 <= top_n <= 50):
        raise ValidationError("Le nombre de recommandations doit etre entre 1 et 50.")

    return {
        "category": category,
        "objective": objective,
        "budget": budget,
        "top_n": top_n,
    }


df_history = load_data()
PRODUCT_STATS = build_product_stats(df_history)

CATEGORIES = sorted(PRODUCT_STATS["product_category_name"].dropna().unique())

CATEGORY_SUMMARY = (
    PRODUCT_STATS.groupby("product_category_name")
    .agg(
        products_count=("product_id", "count"),
        total_revenue=("total_revenue", "sum"),
        total_quantity=("total_quantity", "sum"),
        avg_priority=("priority_score", "mean"),
    )
    .reset_index()
    .sort_values("total_revenue", ascending=False)
)

SUMMARY = {
    "rows": int(len(df_history)),
    "orders_count": int(df_history["order_id"].nunique()),
    "products_count": int(PRODUCT_STATS["product_id"].nunique()),
    "categories_count": int(len(CATEGORIES)),
    "total_revenue": round(float(PRODUCT_STATS["total_revenue"].sum()), 2),
    "min_date": df_history["order_purchase_timestamp"].min().strftime("%Y-%m-%d"),
    "max_date": df_history["order_purchase_timestamp"].max().strftime("%Y-%m-%d"),
}


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "result": None,
        "error_message": None,
        "categories": CATEGORIES,
        "objectives": OBJECTIVES,
        "budgets": BUDGETS,
        "summary": SUMMARY,
        "form_values": {
            "category": ALL_CATEGORIES,
            "objective": "increase_sales",
            "budget": "medium",
            "top_n": "10",
        },
    }

    if request.method == "POST":
        context["form_values"] = request.form.to_dict()

        try:
            payload = parse_form(request.form.to_dict())

            recommendations = prepare_recommendations(
                PRODUCT_STATS,
                payload["category"],
                payload["objective"],
                payload["budget"],
                payload["top_n"],
            )

            context["result"] = {
                "recommendations": recommendations,
                "category": payload["category"],
                "objective_label": OBJECTIVES[payload["objective"]],
                "budget_label": BUDGETS[payload["budget"]],
                "top_n": payload["top_n"],
            }

        except ValidationError as exc:
            context["error_message"] = str(exc)

        except Exception:
            logging.exception("Erreur inattendue")
            context["error_message"] = "Une erreur inattendue est survenue."

    return render_template("index_b4.html", **context)


@app.route("/predict", methods=["POST"])
def predict_api():
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        payload = parse_form(data)

        recommendations = prepare_recommendations(
            PRODUCT_STATS,
            payload["category"],
            payload["objective"],
            payload["budget"],
            payload["top_n"],
        )

        return jsonify(
            {
                "recommendations": recommendations,
                "summary": SUMMARY,
            }
        )

    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        logging.exception("Erreur API inattendue")
        return jsonify({"error": "Une erreur inattendue est survenue."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5003, debug=False)