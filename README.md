# Mission B1 -- Prediction des Ventes Mensuelles (Deploiement Flask)

Application web qui repond a la question :
**"Combien va-t-on vendre du produit X au mois M ?"**

Le modele predit le **total des ventes mensuelles** d'un produit en utilisant
les ventes / quantites / prix des **3 mois precedents** (lag features).
Pas de fuite de donnees : les valeurs du mois cible ne sont jamais utilisees.

---

## Structure du projet

```
Deploiment_ML/
├── B1.csv                  # Dataset historique (~500 000 transactions)
├── train_model.py          # Agregation mensuelle + lags + entrainement
├── app.py                  # Application Flask
├── templates/
│   └── index.html          # Interface utilisateur
├── sales_model.pkl         # Meilleur modele (Random Forest ou XGBoost)
├── model_columns.pkl       # Liste ordonnee des features
├── product_encoder.pkl     # LabelEncoder pour les produits
├── monthly_history.pkl     # Historique mensuel (pour calcul auto des lags)
├── requirements.txt
└── venv/
```

---

## Installation (premiere fois)

PowerShell, dans le dossier du projet :

```powershell
python -m venv venv
./venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

---

## Lancer l'application

### 1. Entrainer le modele (a faire une fois)

```powershell
./venv/Scripts/python.exe train_model.py
```

Sortie attendue :
```
Lignes apres nettoyage : 479959
Lignes apres agregation mensuelle : 228
Lignes utilisables (apres lags) : 210
Split chronologique  ->  Train : 168  |  Test : 42
  Random Forest   RMSE=292272.02   MAE=232688.23   R2=0.3697
  XGBoost         RMSE=294010.83   MAE=224405.81   R2=0.3622
Meilleur modele : Random Forest
```

### 2. Demarrer le serveur Flask

```powershell
./venv/Scripts/python.exe app.py
```

**Attendre la ligne `Running on http://127.0.0.1:5000`** (le chargement du modele
prend ~5 secondes). Ne pas faire Ctrl+C avant.

### 3. Ouvrir le navigateur

http://127.0.0.1:5000

---

## Comment tester

Le formulaire demande seulement 3 champs :

1. **Produit** : Laptop, Tablet, Phone, Monitor, Mouse, Keyboard
2. **Annee cible** (ex. 2023)
3. **Mois cible** (1 a 12)

L'application :
- recupere automatiquement les ventes / quantites / prix des **3 mois precedents**
- calcule les lag features
- predit le total du mois cible
- affiche la prediction + les valeurs reelles si elles existent dans le dataset

### Cas de test recommandes

**A. Verifier sur des donnees connues** (le mois cible est dans B1.csv)

| Produit | Annee | Mois | Ce qu'on verifie                          |
|---------|-------|------|-------------------------------------------|
| Phone   | 2022  | 11   | Predit ~ 8.1M, reel ~ 7.9M (ecart ~ 3%)  |
| Laptop  | 2022  | 6    | Verifier la coherence avec le reel       |
| Tablet  | 2021  | 12   | Idem                                      |

**B. Predire le futur** (pas de valeur reelle dans le dataset)

| Produit  | Annee | Mois | Resultat                                 |
|----------|-------|------|------------------------------------------|
| Laptop   | 2023  | 3    | Prediction sans valeur reelle (futur)    |
| Keyboard | 2023  | 6    | Idem                                     |

**C. Validation des erreurs**

| Saisie                 | Erreur attendue                         |
|------------------------|-----------------------------------------|
| Mouse, 2020-02         | "Historique insuffisant ... 3 mois"     |
| Mois = 13              | "Le mois doit etre entre 1 et 12"       |
| Produit vide           | "Champs manquants : product"            |

---

## Pipeline complet

```
B1.csv  ──►  Nettoyage (doublons, 2 derniers mois)
            ──►  Agregation par MOIS x PRODUIT
                ──►  Lag features (ventes / qty / prix t-1, t-2, t-3)
                    ──►  Split chronologique 80/20
                        ──►  Random Forest + XGBoost
                            ──►  Sauvegarde du meilleur (.pkl)
                                ──►  Flask sert les predictions
```

### Features utilisees (12 au total)

| Feature           | Description                                  |
|-------------------|----------------------------------------------|
| year, month, quarter | Variables temporelles                     |
| product_enc       | Produit encode                               |
| lag_1_ventes ... lag_3_ventes | Ventes des 3 mois precedents     |
| roll_3_ventes     | Moyenne mobile sur 3 mois                    |
| lag_1_qty, lag_2_qty | Quantites vendues les 2 mois precedents   |
| lag_1_prix, lag_2_prix | Prix moyens les 2 mois precedents       |

---

## Auteur

Mahdi Mzoughi -- Mission B1
