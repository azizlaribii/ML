"""
Entrainement du modele de prediction des ventes MENSUELLES (Mission B1).

Objectif :
    "Combien va-t-on vendre du produit X au mois M ?"

Pipeline :
    1. Charge B1.csv
    2. Nettoie (doublons + 2 derniers mois incomplets)
    3. Agrege par MOIS x PRODUIT (ventes_mois, qty_mois, prix_moyen)
    4. Cree des LAG FEATURES (ventes / quantite / prix des mois precedents)
       -- pas de fuite de donnees : on n'utilise PAS les valeurs du mois cible.
    5. Entraine Random Forest et XGBoost (split chronologique)
    6. Sauvegarde le meilleur modele + l'historique mensuel + l'encoder produit.

Lancer :  python train_model.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "B1.csv"
MODEL_PATH = BASE_DIR / "sales_model.pkl"
COLUMNS_PATH = BASE_DIR / "model_columns.pkl"
ENCODER_PATH = BASE_DIR / "product_encoder.pkl"
HISTORY_PATH = BASE_DIR / "monthly_history.pkl"

FEATURES = [
    "year", "month", "quarter", "product_enc",
    "lag_1_ventes", "lag_2_ventes", "lag_3_ventes", "roll_3_ventes",
    "lag_1_qty", "lag_2_qty",
    "lag_1_prix", "lag_2_prix",
]


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.drop_duplicates()

    last_period = df["date"].dt.to_period("M").max()
    excluded = [last_period, last_period - 1]
    df = df[~df["date"].dt.to_period("M").isin(excluded)]
    return df


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["annee_mois"] = df["date"].dt.to_period("M")
    agg = (
        df.groupby(["annee_mois", "product"])
          .agg(
              ventes_mois=("total", "sum"),
              qty_mois=("quantity", "sum"),
              prix_moyen=("unit_price", "mean"),
          )
          .reset_index()
    )
    agg["date"] = agg["annee_mois"].dt.to_timestamp()
    agg = agg.drop(columns="annee_mois")
    return agg.sort_values(["product", "date"]).reset_index(drop=True)


def add_lag_features(agg: pd.DataFrame, encoder: LabelEncoder) -> pd.DataFrame:
    agg = agg.copy()
    agg["year"] = agg["date"].dt.year
    agg["month"] = agg["date"].dt.month
    agg["quarter"] = agg["date"].dt.quarter
    agg["product_enc"] = encoder.transform(agg["product"])

    grp_v = agg.groupby("product")["ventes_mois"]
    agg["lag_1_ventes"] = grp_v.shift(1)
    agg["lag_2_ventes"] = grp_v.shift(2)
    agg["lag_3_ventes"] = grp_v.shift(3)
    agg["roll_3_ventes"] = (
        grp_v.shift(1).rolling(3).mean().reset_index(0, drop=True)
    )

    grp_q = agg.groupby("product")["qty_mois"]
    agg["lag_1_qty"] = grp_q.shift(1)
    agg["lag_2_qty"] = grp_q.shift(2)

    grp_p = agg.groupby("product")["prix_moyen"]
    agg["lag_1_prix"] = grp_p.shift(1)
    agg["lag_2_prix"] = grp_p.shift(2)

    return agg


def main() -> None:
    print("=" * 60)
    print("Entrainement -- Prediction des ventes MENSUELLES")
    print("=" * 60)

    df = load_and_clean(DATA_PATH)
    print(f"Lignes apres nettoyage : {len(df)}")

    monthly = aggregate_monthly(df)
    print(f"Lignes apres agregation mensuelle : {len(monthly)}")

    encoder = LabelEncoder()
    encoder.fit(monthly["product"])

    monthly = add_lag_features(monthly, encoder)
    train_df = monthly.dropna().reset_index(drop=True)
    print(f"Lignes utilisables pour l'entrainement (apres lags) : {len(train_df)}")

    X = train_df[FEATURES]
    y = train_df["ventes_mois"]

    seuil = train_df["date"].quantile(0.8)
    mask_train = train_df["date"] <= seuil
    X_train, X_test = X[mask_train], X[~mask_train]
    y_train, y_test = y[mask_train], y[~mask_train]
    print(f"Split chronologique  ->  Train : {len(X_train)}  |  Test : {len(X_test)}")

    modeles = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=6, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            random_state=42, n_jobs=-1, verbosity=0,
        ),
    }

    print("\nResultats des modeles :")
    scores = {}
    for nom, mod in modeles.items():
        mod.fit(X_train, y_train)
        pred = mod.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        scores[nom] = {"model": mod, "RMSE": rmse, "MAE": mae, "R2": r2}
        print(f"  {nom:14s}  RMSE={rmse:10.2f}   MAE={mae:10.2f}   R2={r2:.4f}")

    best_name = max(scores, key=lambda k: scores[k]["R2"])
    best_model = scores[best_name]["model"]
    print(f"\nMeilleur modele : {best_name}")

    history = monthly[["product", "date", "ventes_mois", "qty_mois", "prix_moyen"]].copy()

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(FEATURES, COLUMNS_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(history, HISTORY_PATH)

    print("\nArtefacts sauvegardes :")
    print(f"  {MODEL_PATH.name}      (modele {best_name})")
    print(f"  {COLUMNS_PATH.name}")
    print(f"  {ENCODER_PATH.name}")
    print(f"  {HISTORY_PATH.name}    (historique mensuel pour calcul des lags)")
    print("\nTermine. Lancer maintenant : python app.py")


if __name__ == "__main__":
    main()
