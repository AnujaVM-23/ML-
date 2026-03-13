"""
Chapter 3 – Q1
Olivetti Faces Classification
Output includes graphs for visualization
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# -----------------------------
# Load Dataset
# -----------------------------

print("Loading dataset...")

data = fetch_olivetti_faces()

X = data.data
y = data.target

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# -----------------------------
# Constants
# -----------------------------

seeds = range(10)
test_size = 0.3

# -----------------------------
# TASK 1 – Decision Tree
# -----------------------------

print("\nRunning Decision Tree...")

dt_results = {}

for criterion in ["gini", "entropy"]:

    accuracies = []

    for seed in seeds:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=seed
        )

        model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=15,
            min_samples_split=5,
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        accuracies.append(acc)

    dt_results[criterion] = np.mean(accuracies) * 100

# -----------------------------
# TASK 2 – Random Forest
# -----------------------------

print("\nRunning Random Forest...")

rf_results = {}

for feature_ratio in [0.2, 0.4, 0.6]:

    accuracies = []

    for seed in seeds:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=seed
        )

        model = RandomForestClassifier(
            n_estimators=50,
            max_features=feature_ratio,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        accuracies.append(acc)

    rf_results[int(feature_ratio*100)] = np.mean(accuracies) * 100

# -----------------------------
# TASK 3 – XGBoost
# -----------------------------

print("\nRunning XGBoost...")

xgb_results = {}

for trees in [50, 100]:

    model = XGBClassifier(
        n_estimators=trees,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)

    xgb_results[trees] = acc * 100


# -----------------------------
# PRINT RESULTS
# -----------------------------

print("\nResults")

print("\nDecision Tree")
for k,v in dt_results.items():
    print(k, ":", round(v,2), "%")

print("\nRandom Forest")
for k,v in rf_results.items():
    print("max_features",k,"% :", round(v,2), "%")

print("\nXGBoost")
for k,v in xgb_results.items():
    print("trees",k,":", round(v,2), "%")


# -----------------------------
# GRAPH 1 – Decision Tree
# -----------------------------

plt.style.use("seaborn-v0_8-darkgrid")

fig, ax = plt.subplots(figsize=(6, 5))

dt_labels = ["Gini", "Entropy"]
dt_vals = list(dt_results.values())
dt_colors = ["#FF6B6B", "#4ECDC4"]

bars = ax.bar(dt_labels, dt_vals, color=dt_colors, edgecolor="#333333", linewidth=1.2, width=0.5)

for bar, val in zip(bars, dt_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)

ax.set_title("Decision Tree Accuracy", fontsize=14, fontweight="bold", color="#2C3E50")
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, max(dt_vals) + 8)
plt.tight_layout()
plt.savefig("graph1_decision_tree.png", dpi=150)


# -----------------------------
# GRAPH 2 – Random Forest
# -----------------------------

fig, ax = plt.subplots(figsize=(7, 5))

rf_labels = [str(k) + "%" for k in rf_results.keys()]
rf_vals = list(rf_results.values())
rf_colors = ["#F7DC6F", "#48C9B0", "#5DADE2"]

bars = ax.bar(rf_labels, rf_vals, color=rf_colors, edgecolor="#333333", linewidth=1.2, width=0.45)

for bar, val in zip(bars, rf_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)

ax.set_title("Random Forest Accuracy", fontsize=14, fontweight="bold", color="#2C3E50")
ax.set_xlabel("Feature Percentage", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, max(rf_vals) + 8)
plt.tight_layout()
plt.savefig("graph2_random_forest.png", dpi=150)


# -----------------------------
# GRAPH 3 – XGBoost
# -----------------------------

fig, ax = plt.subplots(figsize=(6, 5))

xgb_labels = [str(k) + " Trees" for k in xgb_results.keys()]
xgb_vals = list(xgb_results.values())
xgb_colors = ["#AF7AC5", "#F1948A"]

bars = ax.bar(xgb_labels, xgb_vals, color=xgb_colors, edgecolor="#333333", linewidth=1.2, width=0.45)

for bar, val in zip(bars, xgb_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)

ax.set_title("XGBoost Accuracy", fontsize=14, fontweight="bold", color="#2C3E50")
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, max(xgb_vals) + 8)
plt.tight_layout()
plt.savefig("graph3_xgboost.png", dpi=150)


# -----------------------------
# GRAPH 4 – Comparison
# -----------------------------

labels = [
    "DT-Gini",
    "DT-Entropy",
    "RF-20%",
    "RF-40%",
    "RF-60%",
    "XGB-50",
    "XGB-100"
]

values = [
    dt_results["gini"],
    dt_results["entropy"],
    rf_results[20],
    rf_results[40],
    rf_results[60],
    xgb_results[50],
    xgb_results[100]
]

fig, ax = plt.subplots(figsize=(11, 6))

comp_colors = ["#FF6B6B", "#4ECDC4", "#F7DC6F", "#48C9B0", "#5DADE2", "#AF7AC5", "#F1948A"]

bars = ax.bar(labels, values, color=comp_colors, edgecolor="#333333", linewidth=1.2, width=0.6)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

ax.set_title("Model Comparison", fontsize=16, fontweight="bold", color="#2C3E50")
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, max(values) + 8)

plt.xticks(rotation=45, ha="right", fontsize=11)
plt.tight_layout()
plt.savefig("graph4_comparison.png", dpi=150)

plt.show()