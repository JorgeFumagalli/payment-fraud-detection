#%% 1. Importação das bibliotecas

from pathlib import Path
import json
import copy
import random

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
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
    auc
)

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)


#%% 2. Configurações gerais e reprodutibilidade

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass


DATA_DIR = Path("processed_data")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


if torch.cuda.is_available():
    DEVICE = torch.device("cuda")

elif (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
):
    DEVICE = torch.device("mps")

else:
    DEVICE = torch.device("cpu")


print(f"PyTorch version: {torch.__version__}")
print(f"Device utilizado: {DEVICE}")


#%% 3. Carregamento dos dados processados

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

X_validation = pd.read_csv(
    DATA_DIR / "X_validation.csv"
)

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv"
)


y_train = (
    pd.read_csv(
        DATA_DIR / "y_train.csv"
    )["has_cbk"]
    .astype(int)
)

y_validation = (
    pd.read_csv(
        DATA_DIR / "y_validation.csv"
    )["has_cbk"]
    .astype(int)
)

y_test = (
    pd.read_csv(
        DATA_DIR / "y_test.csv"
    )["has_cbk"]
    .astype(int)
)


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

assert len(X_train) == len(y_train)
assert len(X_validation) == len(y_validation)
assert len(X_test) == len(y_test)


print("Dados carregados com sucesso.")

print(f"Train:      {X_train.shape}")
print(f"Validation: {X_validation.shape}")
print(f"Test:       {X_test.shape}")


#%% 4. Conversão para arrays NumPy

X_train_np = X_train.to_numpy(
    dtype=np.float32
)

X_validation_np = X_validation.to_numpy(
    dtype=np.float32
)

X_test_np = X_test.to_numpy(
    dtype=np.float32
)


y_train_np = y_train.to_numpy(
    dtype=np.int64
)

y_validation_np = y_validation.to_numpy(
    dtype=np.int64
)

y_test_np = y_test.to_numpy(
    dtype=np.int64
)


N_FEATURES = X_train_np.shape[1]
if N_FEATURES != 18:
    raise ValueError(f"Expected 18 anomaly features; found {N_FEATURES}.")

print(
    f"Número de features: {N_FEATURES}"
)


#%% 5. Definição da arquitetura do Autoencoder

class Autoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        latent_dim=3,
        dropout=0.05
    ):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(
                input_dim,
                12
            ),

            nn.BatchNorm1d(12),

            nn.LeakyReLU(
                negative_slope=0.1
            ),

            nn.Dropout(dropout),

            nn.Linear(
                12,
                6
            ),

            nn.BatchNorm1d(6),

            nn.LeakyReLU(
                negative_slope=0.1
            ),

            nn.Linear(
                6,
                latent_dim
            )
        )


        self.decoder = nn.Sequential(

            nn.Linear(
                latent_dim,
                6
            ),

            nn.BatchNorm1d(6),

            nn.LeakyReLU(
                negative_slope=0.1
            ),

            nn.Linear(
                6,
                12
            ),

            nn.BatchNorm1d(12),

            nn.LeakyReLU(
                negative_slope=0.1
            ),

            nn.Linear(
                12,
                input_dim
            )
        )


        self.apply(
            self._initialize_weights
        )


    def _initialize_weights(
        self,
        layer
    ):

        if isinstance(
            layer,
            nn.Linear
        ):

            nn.init.kaiming_normal_(
                layer.weight,
                a=0.1,
                nonlinearity="leaky_relu"
            )

            if layer.bias is not None:

                nn.init.zeros_(
                    layer.bias
                )


    def forward(
        self,
        x
    ):

        latent = self.encoder(x)

        reconstruction = self.decoder(
            latent
        )

        return reconstruction


#%% 6. Função para divisão interna do treino

def temporal_internal_split(
    X,
    train_fraction=0.85
):
    """
    Divide o período de treino preservando a ordem temporal.

    A parte final do treino é utilizada somente para
    Early Stopping e ajuste da learning rate.
    """

    split_index = int(
        len(X) * train_fraction
    )

    X_fit = X[
        :split_index
    ]

    X_early_stop = X[
        split_index:
    ]

    return (
        X_fit,
        X_early_stop
    )


#%% 7. Função de treinamento do Autoencoder

def train_autoencoder(
    X,
    model_name,
    max_epochs=300,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=1e-5,
    patience=25
):

    X_fit, X_early_stop = (
        temporal_internal_split(X)
    )


    fit_tensor = torch.tensor(
        X_fit,
        dtype=torch.float32
    )

    validation_tensor = torch.tensor(
        X_early_stop,
        dtype=torch.float32
    )


    train_loader = DataLoader(

        TensorDataset(
            fit_tensor
        ),

        batch_size=batch_size,

        shuffle=True,

        num_workers=0,

        pin_memory=(
            DEVICE.type == "cuda"
        )
    )


    model = Autoencoder(
        input_dim=X.shape[1]
    ).to(DEVICE)


    criterion = nn.MSELoss()


    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=learning_rate,

        weight_decay=weight_decay
    )


    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=10,

            min_lr=1e-6
        )
    )


    best_validation_loss = np.inf

    best_state = None

    epochs_without_improvement = 0


    history = {
        "train_loss": [],
        "validation_loss": [],
        "learning_rate": []
    }


    validation_tensor = (
        validation_tensor
        .to(DEVICE)
    )


    for epoch in range(
        1,
        max_epochs + 1
    ):

        # -----------------------------
        # Treinamento
        # -----------------------------

        model.train()

        epoch_losses = []


        for (batch,) in train_loader:

            batch = batch.to(
                DEVICE,
                non_blocking=True
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            reconstruction = model(
                batch
            )


            loss = criterion(
                reconstruction,
                batch
            )


            loss.backward()


            optimizer.step()


            epoch_losses.append(
                loss.item()
            )


        train_loss = np.mean(
            epoch_losses
        )


        # -----------------------------
        # Validação interna
        # -----------------------------

        model.eval()


        with torch.no_grad():

            validation_reconstruction = (
                model(
                    validation_tensor
                )
            )

            validation_loss = (
                criterion(
                    validation_reconstruction,
                    validation_tensor
                )
                .item()
            )


        scheduler.step(
            validation_loss
        )


        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )


        history[
            "train_loss"
        ].append(train_loss)

        history[
            "validation_loss"
        ].append(validation_loss)

        history[
            "learning_rate"
        ].append(current_lr)


        # -----------------------------
        # Early Stopping
        # -----------------------------

        if (
            validation_loss
            <
            best_validation_loss - 1e-4
        ):

            best_validation_loss = (
                validation_loss
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0


        else:

            epochs_without_improvement += 1


        if (
            epoch == 1
            or epoch % 25 == 0
        ):

            print(
                f"{model_name} | "
                f"Epoch {epoch:03d} | "
                f"Train: {train_loss:.6f} | "
                f"Val: {validation_loss:.6f} | "
                f"LR: {current_lr:.6f}"
            )


        if (
            epochs_without_improvement
            >= patience
        ):

            print(
                f"\nEarly stopping em "
                f"{epoch} epochs."
            )

            break


    model.load_state_dict(
        best_state
    )


    model.eval()


    print(
        f"{model_name} concluído. "
        f"Melhor validation loss: "
        f"{best_validation_loss:.6f}"
    )


    return (
        model,
        pd.DataFrame(history)
    )


#%% 8. Função para cálculo do Reconstruction Error

def reconstruction_error(
    model,
    X
):

    model.eval()


    tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )


    with torch.no_grad():

        reconstruction = model(
            tensor
        )


        errors = torch.mean(

            (
                tensor
                - reconstruction
            ) ** 2,

            dim=1
        )


    return (
        errors
        .cpu()
        .numpy()
    )


#%% 9. Funções de avaliação

def score_metrics(
    y_true,
    scores
):

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            scores
        )
    )


    return {

        "average_precision":
            average_precision_score(
                y_true,
                scores
            ),

        "pr_auc":
            auc(
                recall,
                precision
            ),

        "roc_auc":
            roc_auc_score(
                y_true,
                scores
            )
    }


def best_f2_threshold(
    y_true,
    scores
):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )


    precision = precision[:-1]
    recall = recall[:-1]


    beta_squared = 4


    denominator = (
        beta_squared * precision
        + recall
    )


    f2 = np.divide(

        5 * precision * recall,

        denominator,

        out=np.zeros_like(
            denominator
        ),

        where=denominator != 0
    )


    index = np.argmax(
        f2
    )


    return {

        "threshold":
            float(
                thresholds[index]
            ),

        "f2_validation":
            float(
                f2[index]
            ),

        "precision_validation":
            float(
                precision[index]
            ),

        "recall_validation":
            float(
                recall[index]
            )
    }


def classification_metrics(
    y_true,
    scores,
    threshold
):

    predictions = (
        scores >= threshold
    ).astype(int)


    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )
        .ravel()
    )


    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )


    return {

        "accuracy":
            accuracy_score(
                y_true,
                predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "precision":
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "recall":
            recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "specificity":
            specificity,

        "f1":
            f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "f2":
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0
            ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


#%% 10. Isolation Forest

isolation_forest = IsolationForest(

    n_estimators=500,

    contamination="auto",

    random_state=SEED,

    n_jobs=-1
)


isolation_forest.fit(
    X_train_np
)


# score_samples:
# maior = mais normal
#
# Invertemos para:
# maior = maior risco.

if_validation_score = (
    -isolation_forest
    .score_samples(
        X_validation_np
    )
)

if_test_score = (
    -isolation_forest
    .score_samples(
        X_test_np
    )
)


print(
    "Isolation Forest concluído."
)


#%% 11. Treinamento do Autoencoder totalmente não supervisionado

unsupervised_ae, history_u_ae = (
    train_autoencoder(

        X_train_np,

        model_name="Unsupervised AE"
    )
)


u_validation_score = (
    reconstruction_error(
        unsupervised_ae,
        X_validation_np
    )
)

u_test_score = (
    reconstruction_error(
        unsupervised_ae,
        X_test_np
    )
)


#%% 12. Treinamento do One-Class Autoencoder

X_train_normal = X_train_np[
    y_train_np == 0
]


print(
    f"Registros do OC-AE: "
    f"{len(X_train_normal):,}"
)


one_class_ae, history_oc_ae = (
    train_autoencoder(

        X_train_normal,

        model_name="One-Class AE"
    )
)


oc_validation_score = (
    reconstruction_error(
        one_class_ae,
        X_validation_np
    )
)

oc_test_score = (
    reconstruction_error(
        one_class_ae,
        X_test_np
    )
)


#%% 13. Organização dos scores

validation_scores = {

    "Isolation Forest":
        if_validation_score,

    "Unsupervised AE":
        u_validation_score,

    "One-Class AE":
        oc_validation_score
}


test_scores = {

    "Isolation Forest":
        if_test_score,

    "Unsupervised AE":
        u_test_score,

    "One-Class AE":
        oc_test_score
}


#%% 14. Avaliação contínua na validação

validation_results = []


for model_name, scores in (
    validation_scores.items()
):

    metrics = score_metrics(
        y_validation_np,
        scores
    )


    validation_results.append({

        "model": model_name,

        **metrics
    })


validation_results = (
    pd.DataFrame(
        validation_results
    )
    .sort_values(
        "average_precision",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nMÉTRICAS CONTÍNUAS — VALIDATION"
)

print(
    validation_results
    .round(4)
    .to_string(index=False)
)


#%% 15. Escolha dos thresholds na validação

thresholds = {}


for model_name, scores in (
    validation_scores.items()
):

    thresholds[
        model_name
    ] = best_f2_threshold(

        y_validation_np,

        scores
    )


threshold_table = (
    pd.DataFrame
    .from_dict(
        thresholds,
        orient="index"
    )
    .reset_index(
        names="model"
    )
)


print(
    "\nTHRESHOLDS — VALIDATION"
)

print(
    threshold_table
    .round(4)
    .to_string(index=False)
)


#%% 16. Avaliação final no conjunto de teste

final_results = []


for model_name, scores in (
    test_scores.items()
):

    continuous = score_metrics(
        y_test_np,
        scores
    )


    threshold = (
        thresholds[
            model_name
        ]["threshold"]
    )


    classification = (
        classification_metrics(

            y_test_np,

            scores,

            threshold
        )
    )


    final_results.append({

        "model": model_name,

        "threshold": threshold,

        **continuous,

        **classification
    })


final_results = (
    pd.DataFrame(
        final_results
    )
    .sort_values(
        "average_precision",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nCOMPARAÇÃO FINAL — TEST"
)

print(
    final_results
    .round(4)
    .to_string(index=False)
)


#%% 17. Curva Precision-Recall

plt.figure(
    figsize=(9, 6)
)


for model_name, scores in (
    test_scores.items()
):

    precision, recall, _ = (
        precision_recall_curve(
            y_test_np,
            scores
        )
    )


    ap = average_precision_score(
        y_test_np,
        scores
    )


    plt.plot(

        recall,

        precision,

        label=(
            f"{model_name} "
            f"(AP={ap:.3f})"
        )
    )


baseline = y_test_np.mean()


plt.axhline(

    baseline,

    linestyle="--",

    label=(
        f"Baseline "
        f"({baseline:.3f})"
    )
)


plt.title(
    "Precision-Recall Curve — Test"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()

plt.tight_layout()
plt.show()


#%% 18. Curva ROC

plt.figure(
    figsize=(9, 6)
)


for model_name, scores in (
    test_scores.items()
):

    fpr, tpr, _ = roc_curve(
        y_test_np,
        scores
    )


    roc_auc = roc_auc_score(
        y_test_np,
        scores
    )


    plt.plot(

        fpr,

        tpr,

        label=(
            f"{model_name} "
            f"(AUC={roc_auc:.3f})"
        )
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)


plt.title(
    "ROC Curve — Test"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.legend()

plt.tight_layout()
plt.show()


#%% 19. Distribuição dos Reconstruction Errors

figures = [

    (
        "Unsupervised AE",
        u_test_score
    ),

    (
        "One-Class AE",
        oc_test_score
    )
]


for model_name, scores in figures:

    plt.figure(
        figsize=(9, 6)
    )


    plt.hist(

        scores[
            y_test_np == 0
        ],

        bins=40,

        alpha=0.6,

        density=True,

        label="Sem chargeback"
    )


    plt.hist(

        scores[
            y_test_np == 1
        ],

        bins=40,

        alpha=0.6,

        density=True,

        label="Chargeback"
    )


    plt.axvline(

        thresholds[
            model_name
        ]["threshold"],

        linestyle="--",

        label="Threshold"
    )


    plt.title(
        f"Reconstruction Error — {model_name}"
    )

    plt.xlabel(
        "Reconstruction Error"
    )

    plt.ylabel(
        "Density"
    )

    plt.legend()

    plt.tight_layout()
    plt.show()


#%% 20. Histórico de treinamento dos Autoencoders

for model_name, history in [

    (
        "Unsupervised AE",
        history_u_ae
    ),

    (
        "One-Class AE",
        history_oc_ae
    )
]:

    plt.figure(
        figsize=(9, 5)
    )


    plt.plot(
        history["train_loss"],
        label="Train"
    )

    plt.plot(
        history["validation_loss"],
        label="Validation"
    )


    plt.title(
        f"Training History — {model_name}"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")

    plt.legend()

    plt.tight_layout()
    plt.show()


#%% 21. Predições finais do conjunto de teste

test_predictions = meta_test.copy()

test_predictions[
    "has_cbk"
] = y_test_np


score_mapping = {

    "Isolation Forest":
        if_test_score,

    "Unsupervised AE":
        u_test_score,

    "One-Class AE":
        oc_test_score
}


for model_name, scores in (
    score_mapping.items()
):

    prefix = (
        model_name
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


    test_predictions[
        f"{prefix}_score"
    ] = scores


    test_predictions[
        f"{prefix}_prediction"
    ] = (

        scores

        >= thresholds[
            model_name
        ]["threshold"]

    ).astype(int)


print(f"Test prediction records generated locally: {len(test_predictions)} (individual rows redacted).")


#%% 22. Salvamento dos modelos

joblib.dump(

    isolation_forest,

    MODEL_DIR
    / "isolation_forest.joblib"
)


torch.save(

    {
        "model_state_dict":
            unsupervised_ae.state_dict(),

        "input_dim":
            N_FEATURES,

        "latent_dim":
            3
    },

    MODEL_DIR
    / "unsupervised_autoencoder.pt"
)


torch.save(

    {
        "model_state_dict":
            one_class_ae.state_dict(),

        "input_dim":
            N_FEATURES,

        "latent_dim":
            3
    },

    MODEL_DIR
    / "one_class_autoencoder.pt"
)


print(
    "Modelos salvos com sucesso."
)


#%% 23. Salvamento dos resultados

history_u_ae.to_csv(

    RESULT_DIR
    / "history_unsupervised_ae.csv",

    index=False
)


history_oc_ae.to_csv(

    RESULT_DIR
    / "history_one_class_ae.csv",

    index=False
)


validation_results.to_csv(

    RESULT_DIR
    / "validation_metrics.csv",

    index=False
)


threshold_table.to_csv(

    RESULT_DIR
    / "validation_thresholds.csv",

    index=False
)


final_results.to_csv(

    RESULT_DIR
    / "final_model_comparison.csv",

    index=False
)


test_predictions.to_csv(

    RESULT_DIR
    / "test_predictions.csv",

    index=False
)


with open(

    RESULT_DIR
    / "thresholds.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        thresholds,

        file,

        indent=4,

        ensure_ascii=False
    )


print(
    "Resultados salvos com sucesso."
)


#%% 24. Melhor modelo final

# A ESCOLHA E FEITA PELA AP DA VALIDACAO, SEM CONSULTAR O TESTE.
# A tabela final pode continuar ordenada por AP do teste para descricao,
# mas essa ordenacao NAO determina o modelo selecionado.
selected_model_name = str(validation_results.iloc[0]["model"])
best_model = final_results.loc[
    final_results["model"] == selected_model_name
].iloc[0]


print("=" * 70)
print("MODELO SELECIONADO PELA VALIDACAO — AVALIACAO NO TESTE")
print("=" * 70)

print(
    f"Modelo:             "
    f"{best_model['model']}"
)

print(
    f"Average Precision:  "
    f"{best_model['average_precision']:.4f}"
)

print(
    f"PR-AUC:             "
    f"{best_model['pr_auc']:.4f}"
)

print(
    f"ROC-AUC:            "
    f"{best_model['roc_auc']:.4f}"
)

print(
    f"Precision:          "
    f"{best_model['precision']:.4f}"
)

print(
    f"Recall:             "
    f"{best_model['recall']:.4f}"
)

print(
    f"F2:                 "
    f"{best_model['f2']:.4f}"
)

print("=" * 70)
# Nota: essa correcao nao altera treinamento, thresholds nem scores do teste.