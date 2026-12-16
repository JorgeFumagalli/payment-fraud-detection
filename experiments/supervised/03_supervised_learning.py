# -*- coding: utf-8 -*-
"""
====================================================================
PAYMENT FRAUD DETECTION — SCRIPT 03
Supervised Learning Benchmark
====================================================================
Responsibility:
- Consume the model-ready artifacts from Script 02;
- Train supervised models only;
- Tune tree models using time-aware CV inside train;
- Select model and decision thresholds on validation;
- Evaluate once on the out-of-time test set;
- Export metrics, predictions, explainability and business diagnostics.

No raw-data EDA or feature engineering is repeated here.
====================================================================
"""

#%% 1. Imports and general settings

from pathlib import Path
import copy
import json
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)

from xgboost import XGBClassifier
import shap

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DATA_DIR = Path("artifacts") / "processed"
MODEL_DIR = Path("models") / "supervised"
RESULT_DIR = Path("outputs") / "supervised"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
SHAP_DIR = RESULT_DIR / "shap"

for directory in [MODEL_DIR, TABLE_DIR, FIGURE_DIR, SHAP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"PyTorch: {torch.__version__}")
print(f"Device: {DEVICE}")


#%% 2. Load model-ready artifacts

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_validation = pd.read_csv(DATA_DIR / "X_validation.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

X_train_scaled = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
X_validation_scaled = pd.read_csv(DATA_DIR / "X_validation_scaled.csv")
X_test_scaled = pd.read_csv(DATA_DIR / "X_test_scaled.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv")["has_cbk"].astype(int)
y_validation = pd.read_csv(DATA_DIR / "y_validation.csv")["has_cbk"].astype(int)
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["has_cbk"].astype(int)

meta_test = pd.read_csv(
    DATA_DIR / "meta_test.csv",
    parse_dates=["transaction_date"]
)

with open(
    DATA_DIR / "feature_columns.json",
    "r",
    encoding="utf-8"
) as file:
    FEATURE_COLUMNS = json.load(file)

assert list(X_train.columns) == FEATURE_COLUMNS
assert list(X_validation.columns) == FEATURE_COLUMNS
assert list(X_test.columns) == FEATURE_COLUMNS
assert list(X_train_scaled.columns) == FEATURE_COLUMNS

print("Processed artifacts loaded successfully.")
print(f"Train:      {X_train.shape}")
print(f"Validation: {X_validation.shape}")
print(f"Test:       {X_test.shape}")


#%% 3. Evaluation helper functions

def continuous_metrics(y_true, scores):
    precision, recall, _ = precision_recall_curve(y_true, scores)

    return {
        "average_precision": average_precision_score(y_true, scores),
        "pr_auc": auc(recall, precision),
        "roc_auc": roc_auc_score(y_true, scores),
    }


def best_f2_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = 4 * precision + recall

    f2 = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0
    )

    best_index = int(np.argmax(f2))

    return {
        "threshold": float(thresholds[best_index]),
        "f2_validation": float(f2[best_index]),
        "precision_validation": float(precision[best_index]),
        "recall_validation": float(recall[best_index]),
    }


def classification_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, predictions, zero_division=0),
        "f2": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


#%% 4. Train-internal temporal cross-validation setup

TIME_CV = TimeSeriesSplit(n_splits=3)

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
scale_pos_weight = negative_count / positive_count

print(f"Train class ratio (negative / positive): {scale_pos_weight:.3f}")


#%% 5. Logistic Regression

logistic_regression = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=SEED
)

logistic_regression.fit(
    X_train_scaled,
    y_train
)

lr_validation_score = logistic_regression.predict_proba(
    X_validation_scaled
)[:, 1]

lr_test_score = logistic_regression.predict_proba(
    X_test_scaled
)[:, 1]

print("Logistic Regression trained.")


#%% 6. Random Forest with time-aware hyperparameter search

rf_search_space = {
    "n_estimators": [200, 300, 400, 500],
    "max_depth": [4, 6, 8, 10, 14, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", 0.7],
}

rf_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        class_weight="balanced",
        random_state=SEED,
        n_jobs=1
    ),
    param_distributions=rf_search_space,
    n_iter=6,
    scoring="average_precision",
    cv=TIME_CV,
    random_state=SEED,
    n_jobs=-1,
    refit=True,
    verbose=0
)

rf_search.fit(X_train, y_train)
random_forest = rf_search.best_estimator_

rf_validation_score = random_forest.predict_proba(
    X_validation
)[:, 1]

rf_test_score = random_forest.predict_proba(
    X_test
)[:, 1]

print("Random Forest trained.")
print(f"Best parameters: {rf_search.best_params_}")
print(f"Best train-CV AP: {rf_search.best_score_:.4f}")


#%% 7. XGBoost with time-aware hyperparameter search

xgb_search_space = {
    "n_estimators": [150, 250, 350, 450],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.02, 0.04, 0.06, 0.10],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [1.0, 3.0, 5.0, 10.0],
}

xgb_search = RandomizedSearchCV(
    estimator=XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=1,
        verbosity=0
    ),
    param_distributions=xgb_search_space,
    n_iter=8,
    scoring="average_precision",
    cv=TIME_CV,
    random_state=SEED,
    n_jobs=-1,
    refit=True,
    verbose=0
)

xgb_search.fit(X_train, y_train)
xgboost_model = xgb_search.best_estimator_

xgb_validation_score = xgboost_model.predict_proba(
    X_validation
)[:, 1]

xgb_test_score = xgboost_model.predict_proba(
    X_test
)[:, 1]

print("XGBoost trained.")
print(f"Best parameters: {xgb_search.best_params_}")
print(f"Best train-CV AP: {xgb_search.best_score_:.4f}")


#%% 8. PyTorch MLP definition

class FraudMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


#%% 9. PyTorch MLP training function

def train_mlp(
    X,
    y,
    max_epochs=300,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=1e-5,
    patience=25,
    train_fraction=0.85,
):
    """
    Train using the first part of the temporal train set and use the final
    part of train for neural-network early stopping only.
    """

    split_index = int(len(X) * train_fraction)

    X_fit = X[:split_index]
    y_fit = y[:split_index]

    X_stop = X[split_index:]
    y_stop = y[split_index:]

    X_fit_tensor = torch.tensor(X_fit, dtype=torch.float32)
    y_fit_tensor = torch.tensor(y_fit, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_fit_tensor, y_fit_tensor),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    X_stop_tensor = torch.tensor(
        X_stop,
        dtype=torch.float32,
        device=DEVICE
    )

    y_stop_tensor = torch.tensor(
        y_stop,
        dtype=torch.float32,
        device=DEVICE
    )

    model = FraudMLP(input_dim=X.shape[1]).to(DEVICE)

    negative_fit = float((y_fit == 0).sum())
    positive_fit = float((y_fit == 1).sum())

    pos_weight = torch.tensor(
        [negative_fit / positive_fit],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=8,
        min_lr=1e-6
    )

    history = {
        "train_loss": [],
        "early_stop_loss": [],
        "learning_rate": [],
    }

    best_loss = np.inf
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses = []

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE, non_blocking=True)
            batch_y = batch_y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))

        model.eval()

        with torch.no_grad():
            stop_logits = model(X_stop_tensor)
            stop_loss = criterion(stop_logits, y_stop_tensor).item()

        scheduler.step(stop_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["early_stop_loss"].append(stop_loss)
        history["learning_rate"].append(current_lr)

        if stop_loss < best_loss - 1e-4:
            best_loss = stop_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"MLP | Epoch {epoch:03d} | "
                f"Train {train_loss:.6f} | "
                f"Early-stop {stop_loss:.6f} | "
                f"LR {current_lr:.6f}"
            )

        if epochs_without_improvement >= patience:
            print(f"MLP early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("MLP training did not produce a valid model state.")

    model.load_state_dict(best_state)
    model.eval()

    return model, pd.DataFrame(history)


def mlp_predict_proba(model, X):
    tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    model.eval()

    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor))

    return probabilities.cpu().numpy()


#%% 10. Train PyTorch MLP

X_train_scaled_np = X_train_scaled.to_numpy(dtype=np.float32)
X_validation_scaled_np = X_validation_scaled.to_numpy(dtype=np.float32)
X_test_scaled_np = X_test_scaled.to_numpy(dtype=np.float32)

y_train_np = y_train.to_numpy(dtype=np.int64)
y_validation_np = y_validation.to_numpy(dtype=np.int64)
y_test_np = y_test.to_numpy(dtype=np.int64)

mlp_model, mlp_history = train_mlp(
    X_train_scaled_np,
    y_train_np
)

mlp_validation_score = mlp_predict_proba(
    mlp_model,
    X_validation_scaled_np
)

mlp_test_score = mlp_predict_proba(
    mlp_model,
    X_test_scaled_np
)

print("PyTorch MLP trained.")


#%% 11. Organize validation and test scores

validation_scores = {
    "Logistic Regression": lr_validation_score,
    "Random Forest": rf_validation_score,
    "XGBoost": xgb_validation_score,
    "MLP": mlp_validation_score,
}

test_scores = {
    "Logistic Regression": lr_test_score,
    "Random Forest": rf_test_score,
    "XGBoost": xgb_test_score,
    "MLP": mlp_test_score,
}


#%% 12. Validation metrics and model selection

validation_rows = []

for model_name, scores in validation_scores.items():
    metrics = continuous_metrics(y_validation_np, scores)
    validation_rows.append({"model": model_name, **metrics})

validation_metrics = (
    pd.DataFrame(validation_rows)
    .sort_values("average_precision", ascending=False)
    .reset_index(drop=True)
)

SELECTED_MODEL = validation_metrics.iloc[0]["model"]

print("\nVALIDATION — CONTINUOUS METRICS")
print(validation_metrics.round(4).to_string(index=False))
print(f"\nModel selected by validation Average Precision: {SELECTED_MODEL}")


#%% 13. Threshold selection on validation only

thresholds = {
    model_name: best_f2_threshold(y_validation_np, scores)
    for model_name, scores in validation_scores.items()
}

threshold_table = (
    pd.DataFrame.from_dict(thresholds, orient="index")
    .reset_index(names="model")
)

print("\nVALIDATION — F2 THRESHOLDS")
print(threshold_table.round(4).to_string(index=False))


#%% 14. Final out-of-time test evaluation

test_rows = []

for model_name, scores in test_scores.items():
    threshold = thresholds[model_name]["threshold"]

    test_rows.append({
        "model": model_name,
        "threshold": threshold,
        **continuous_metrics(y_test_np, scores),
        **classification_metrics(y_test_np, scores, threshold),
    })

test_metrics = (
    pd.DataFrame(test_rows)
    .sort_values("average_precision", ascending=False)
    .reset_index(drop=True)
)

print("\nTEST — OUT-OF-TIME PERFORMANCE")
print(test_metrics.round(4).to_string(index=False))

selected_test_result = test_metrics.loc[
    test_metrics["model"] == SELECTED_MODEL
].iloc[0]

print("\nSELECTED MODEL — TEST RESULT")
print(f"Model:             {SELECTED_MODEL}")
print(f"Average Precision: {selected_test_result['average_precision']:.4f}")
print(f"PR-AUC:            {selected_test_result['pr_auc']:.4f}")
print(f"ROC-AUC:           {selected_test_result['roc_auc']:.4f}")
print(f"Precision:         {selected_test_result['precision']:.4f}")
print(f"Recall:            {selected_test_result['recall']:.4f}")
print(f"F2:                {selected_test_result['f2']:.4f}")


#%% 15. Precision-Recall curves on test

plt.figure(figsize=(9, 6))

for model_name, scores in test_scores.items():
    precision, recall, _ = precision_recall_curve(y_test_np, scores)
    ap = average_precision_score(y_test_np, scores)

    plt.plot(
        recall,
        precision,
        label=f"{model_name} (AP={ap:.3f})"
    )

baseline = y_test_np.mean()

plt.axhline(
    baseline,
    linestyle="--",
    label=f"Baseline ({baseline:.3f})"
)

plt.title("Supervised Models — Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "precision_recall_curves.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 16. ROC curves on test

plt.figure(figsize=(9, 6))

for model_name, scores in test_scores.items():
    fpr, tpr, _ = roc_curve(y_test_np, scores)
    model_auc = roc_auc_score(y_test_np, scores)

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={model_auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random")

plt.title("Supervised Models — ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


#%% 17. Confusion matrices using validation-selected thresholds

for _, row in test_metrics.iterrows():
    model_name = row["model"]

    matrix = np.array([
        [int(row["tn"]), int(row["fp"])],
        [int(row["fn"]), int(row["tp"])],
    ])

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix)

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    ax.set_xticks([0, 1], labels=["Normal", "Chargeback"])
    ax.set_yticks([0, 1], labels=["Normal", "Chargeback"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — Confusion Matrix")

    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


#%% 18. Diagnostic cost sensitivity on the test outcomes

def normalized_cost(row, ratio):
    """Cost = FP + ratio * FN, where ratio = Cost(FN) / Cost(FP)."""
    return row["fp"] + ratio * row["fn"]


cost_ratios = np.linspace(0, 10, 501)
cost_curves = {}

for _, row in test_metrics.iterrows():
    model_name = row["model"]
    cost_curves[model_name] = np.array([
        normalized_cost(row, ratio)
        for ratio in cost_ratios
    ])

plt.figure(figsize=(10, 6))

for model_name, costs in cost_curves.items():
    plt.plot(cost_ratios, costs, label=model_name)

plt.title("Diagnostic Cost Sensitivity — Test")
plt.xlabel("Cost(FN) / Cost(FP)")
plt.ylabel("Normalized Cost")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "cost_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

cost_recommendations = []

for ratio in [0.5, 1.0, 2.0, 5.0, 10.0]:
    costs_at_ratio = {
        model_name: float(
            costs[np.argmin(np.abs(cost_ratios - ratio))]
        )
        for model_name, costs in cost_curves.items()
    }

    best_name = min(costs_at_ratio, key=costs_at_ratio.get)

    cost_recommendations.append({
        "fn_fp_cost_ratio": ratio,
        "lowest_cost_model": best_name,
        "normalized_cost": costs_at_ratio[best_name],
    })

cost_recommendations = pd.DataFrame(cost_recommendations)

print("\nDIAGNOSTIC COST SENSITIVITY")
print(cost_recommendations.to_string(index=False))


#%% 19. Tree-model SHAP explainability

tree_validation_ap = {
    "Random Forest": validation_metrics.loc[
        validation_metrics["model"] == "Random Forest",
        "average_precision"
    ].iloc[0],
    "XGBoost": validation_metrics.loc[
        validation_metrics["model"] == "XGBoost",
        "average_precision"
    ].iloc[0],
}

BEST_TREE_MODEL = max(tree_validation_ap, key=tree_validation_ap.get)

if BEST_TREE_MODEL == "Random Forest":
    shap_model = random_forest
else:
    shap_model = xgboost_model

sample_n = min(300, len(X_test))
X_shap = X_test.iloc[:sample_n].copy()

explainer = shap.TreeExplainer(shap_model)
shap_raw = explainer.shap_values(X_shap)

if isinstance(shap_raw, list):
    shap_values = shap_raw[1]
elif hasattr(shap_raw, "shape") and len(shap_raw.shape) == 3:
    shap_values = shap_raw[:, :, 1]
else:
    shap_values = shap_raw

plt.figure(figsize=(10, 7))
shap.summary_plot(
    shap_values,
    X_shap,
    plot_type="bar",
    max_display=12,
    show=False
)
plt.title(f"SHAP Global Importance — {BEST_TREE_MODEL}")
plt.tight_layout()
plt.savefig(
    SHAP_DIR / "shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(11, 7))
shap.summary_plot(
    shap_values,
    X_shap,
    max_display=12,
    show=False
)
plt.title(f"SHAP Beeswarm — {BEST_TREE_MODEL}")
plt.tight_layout()
plt.savefig(
    SHAP_DIR / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print(f"SHAP generated for: {BEST_TREE_MODEL}")


#%% 20. Build test prediction table

test_predictions = meta_test.copy()
test_predictions["has_cbk"] = y_test_np

for model_name, scores in test_scores.items():
    prefix = model_name.lower().replace(" ", "_").replace("-", "_")
    threshold = thresholds[model_name]["threshold"]

    test_predictions[f"{prefix}_score"] = scores
    test_predictions[f"{prefix}_prediction"] = (
        scores >= threshold
    ).astype(int)


#%% 21. Save models and results

joblib.dump(
    logistic_regression,
    MODEL_DIR / "logistic_regression.joblib"
)

joblib.dump(
    random_forest,
    MODEL_DIR / "random_forest.joblib"
)

joblib.dump(
    xgboost_model,
    MODEL_DIR / "xgboost.joblib"
)

torch.save(
    {
        "model_state_dict": mlp_model.state_dict(),
        "input_dim": X_train_scaled.shape[1],
    },
    MODEL_DIR / "mlp.pt"
)

mlp_history.to_csv(
    TABLE_DIR / "mlp_training_history.csv",
    index=False
)

validation_metrics.to_csv(
    TABLE_DIR / "validation_metrics.csv",
    index=False
)

threshold_table.to_csv(
    TABLE_DIR / "validation_thresholds.csv",
    index=False
)

test_metrics.to_csv(
    TABLE_DIR / "test_metrics.csv",
    index=False
)

cost_recommendations.to_csv(
    TABLE_DIR / "cost_recommendations.csv",
    index=False
)

test_predictions.to_csv(
    TABLE_DIR / "test_predictions.csv",
    index=False
)

with open(
    TABLE_DIR / "selected_model.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            "selected_on": "validation_average_precision",
            "selected_model": SELECTED_MODEL,
            "threshold_selected_on": "validation_f2",
            "threshold": thresholds[SELECTED_MODEL]["threshold"],
        },
        file,
        indent=4
    )

print("Models and supervised results exported successfully.")


#%% 22. Final supervised benchmark summary

print("\n" + "=" * 80)
print("SUPERVISED BENCHMARK COMPLETE")
print("=" * 80)
print(f"Selected model on validation: {SELECTED_MODEL}")
print(f"Test Average Precision:       {selected_test_result['average_precision']:.4f}")
print(f"Test PR-AUC:                  {selected_test_result['pr_auc']:.4f}")
print(f"Test ROC-AUC:                 {selected_test_result['roc_auc']:.4f}")
print(f"Test Precision:               {selected_test_result['precision']:.4f}")
print(f"Test Recall:                  {selected_test_result['recall']:.4f}")
print(f"Test F2:                      {selected_test_result['f2']:.4f}")
print(f"Best explained tree model:    {BEST_TREE_MODEL}")
print(f"Tables:                       {TABLE_DIR.resolve()}")
print(f"Figures:                      {FIGURE_DIR.resolve()}")
print("=" * 80)