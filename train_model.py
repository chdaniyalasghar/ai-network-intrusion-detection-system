"""Train, improve and evaluate the intrusion detection models.

Dataset: NSL-KDD (KDDTrain+ for training, KDDTest+ for final evaluation),
the public intrusion-detection benchmark from the Canadian Institute for
Cybersecurity (CIC), University of New Brunswick. See README.md for the
source and citation.

Improvement protocol (all selection decisions use ONLY a stratified 20%
validation split of KDDTrain+, seed 42; KDDTest+ is touched once at the
end for the final model and once for the original baseline reference):
  1. Confusion-matrix analysis of the original baseline (documented in the
     report; the baseline is re-evaluated at the end for comparison only).
  2. Preprocessing audit: missing values, duplicates, categorical encoding.
  3. Class-imbalance handling: none vs class weights vs custom weights vs
     capped random oversampling of R2L/U2R (training fold only).
  4. Feature selection: Random Forest importance + mutual information
     rankings (training fold only); all 41 vs top 30/20/15/10 features.
  5. Hyperparameter tuning: bounded randomized search for Random Forest,
     XGBoost and LightGBM. (Learning rate / number of boosting iterations
     apply to XGBoost and LightGBM; Random Forest has no learning rate,
     batch size or epochs.)
  6. Model comparison: highest validation macro F1 wins; ties within
     0.10 percentage points prefer the model with the lighter Windows
     installation (Random Forest, then LightGBM, then XGBoost).
  7. Threshold tuning: alert threshold on P(attack) chosen on validation
     probabilities by maximising the F2 score (recall weighted twice as
     heavily as precision, appropriate for intrusion detection).
  8. Final testing: selected configuration retrained on full KDDTrain+
     (with the chosen imbalance handling) and evaluated once on KDDTest+.

Run:  python train_model.py     (full search; roughly 20-30 minutes)
The trained model is already included in model/, so retraining is only
needed to reproduce the experiment.
"""

import json
import time
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ids_core import (
    ATTACK_CATEGORY,
    BASE_DIR,
    CATEGORICAL_COLUMNS,
    CLASSES,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    predict_dataframe,
)

warnings.filterwarnings("ignore")

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "outputs"
SEED = 42

DOWNLOAD_URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}


def ensure_dataset() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in DOWNLOAD_URLS.items():
        path = DATA_DIR / filename
        if not path.exists():
            print(f"Downloading {filename} ...")
            urllib.request.urlretrieve(url, path)


def load_nsl_kdd(filename: str) -> pd.DataFrame:
    columns = FEATURE_COLUMNS + ["label", "difficulty"]
    df = pd.read_csv(DATA_DIR / filename, header=None, names=columns)
    df["category"] = df["label"].map(ATTACK_CATEGORY)
    unknown = sorted(df.loc[df["category"].isna(), "label"].unique())
    if unknown:
        raise ValueError(f"Unmapped NSL-KDD labels in {filename}: {unknown}")
    return df


def make_preprocessor(selected_features) -> ColumnTransformer:
    numeric = [c for c in selected_features if c in NUMERIC_COLUMNS]
    categorical = [c for c in selected_features if c in CATEGORICAL_COLUMNS]
    transformers = []
    if numeric:
        transformers.append(
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), numeric))
    if categorical:
        transformers.append(
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
             categorical))
    return ColumnTransformer(transformers)


def evaluate_predictions(y_true, y_pred) -> dict:
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    binary_true = (y_true != "Normal").astype(int)
    binary_pred = (y_pred != "Normal").astype(int)
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        binary_true, binary_pred, average="binary", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "binary_attack_precision": float(bin_p),
        "binary_attack_recall": float(bin_r),
        "binary_attack_f1": float(bin_f1),
        "binary_accuracy": float(accuracy_score(binary_true, binary_pred)),
        "per_class": {
            cls: {"precision": float(precision[i]), "recall": float(recall[i]),
                  "f1": float(f1[i]), "support": int(support[i])}
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
    }


def threshold_predictions(proba: np.ndarray, classes, threshold: float):
    """Alert when P(attack) >= threshold; class = most probable attack."""
    aligned = np.zeros((len(proba), len(CLASSES)))
    for j, cls in enumerate(classes):
        aligned[:, CLASSES.index(str(cls))] = proba[:, j]
    p_attack = 1.0 - aligned[:, CLASSES.index("Normal")]
    attack_classes = [c for c in CLASSES if c != "Normal"]
    attack_idx = [CLASSES.index(c) for c in attack_classes]
    best = aligned[:, attack_idx].argmax(axis=1)
    return np.array([
        attack_classes[best[i]] if p_attack[i] >= threshold else "Normal"
        for i in range(len(proba))
    ]), p_attack


def oversample_indices(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Capped random oversampling: R2L and U2R are replicated (with
    replacement) up to the Probe class count. Training data only."""
    counts = pd.Series(y).value_counts()
    target = int(counts["Probe"])
    rng = np.random.RandomState(seed)
    idx = list(range(len(y)))
    for cls in ["R2L", "U2R"]:
        pos = np.where(y == cls)[0]
        if len(pos) < target:
            idx.extend(rng.choice(pos, size=target - len(pos), replace=True).tolist())
    idx = np.array(idx)
    rng.shuffle(idx)
    return idx


def fit_eval(estimator, Z_train, y_train, Z_val, y_val, label,
             sample_weight=None, encoded=False):
    start = time.time()
    estimator.fit(Z_train, y_train, sample_weight=sample_weight) \
        if sample_weight is not None else estimator.fit(Z_train, y_train)
    pred = estimator.predict(Z_val)
    if encoded:
        pred = np.array([CLASSES[i] for i in pred])
    metrics = evaluate_predictions(y_val, pred)
    print(f"  {label}: macro F1={metrics['macro_f1']*100:.3f}% "
          f"acc={metrics['accuracy']*100:.3f}% "
          f"attack recall={metrics['binary_attack_recall']*100:.3f}% "
          f"({time.time()-start:.0f}s)", flush=True)
    return estimator, metrics


def slim(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k != "confusion_matrix"}


def save_charts(comparison, test_metrics, train_counts, test_counts,
                importance, threshold_curve, chosen_threshold):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(comparison)); width = 0.25
    for i, metric in enumerate(["accuracy", "macro_f1", "weighted_f1"]):
        ax.bar(x + (i - 1) * width, comparison[metric] * 100, width,
               label=metric.replace("_", " ").title())
    ax.set_xticks(x, comparison["model"], rotation=12, ha="right")
    ax.set_ylabel("Validation score (%)")
    ax.set_title("Model comparison on internal validation split (20% of KDDTrain+)")
    ax.set_ylim(0, 108); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "model_comparison.png"); plt.close(fig)

    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("True category")
    ax.set_title("Confusion matrix on official KDDTest+ set (improved model)")
    limit = cm.max() / 2
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > limit else "black", fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "confusion_matrix.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, [train_counts.get(c, 0) for c in CLASSES], 0.4, label="KDDTrain+")
    ax.bar(x + 0.2, [test_counts.get(c, 0) for c in CLASSES], 0.4, label="KDDTest+")
    ax.set_xticks(x, CLASSES); ax.set_ylabel("Connections (log scale)")
    ax.set_yscale("log"); ax.set_title("Class distribution in NSL-KDD train and test sets")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "class_distribution.png"); plt.close(fig)

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.barh(top.index, top.values, color="#2E5596")
    ax.set_xlabel("Aggregated Random Forest importance (training fold)")
    ax.set_title("Top 15 features by Random Forest importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "feature_importance.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    curve = pd.DataFrame(threshold_curve)
    ax.plot(curve["threshold"], curve["precision"] * 100, label="Attack precision")
    ax.plot(curve["threshold"], curve["recall"] * 100, label="Attack recall")
    ax.plot(curve["threshold"], curve["f2"] * 100, label="F2 score")
    ax.axvline(chosen_threshold, color="red", linestyle="--",
               label=f"Chosen threshold = {chosen_threshold:.2f}")
    ax.set_xlabel("Alert threshold on P(attack)")
    ax.set_ylabel("Validation score (%)")
    ax.set_title("Threshold tuning on validation probabilities")
    ax.set_ylim(90, 100.5); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "threshold_tuning.png"); plt.close(fig)


def main() -> None:
    started = time.time()
    ensure_dataset()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_nsl_kdd("KDDTrain+.txt")
    test_df = load_nsl_kdd("KDDTest+.txt")
    print(f"KDDTrain+ rows: {len(train_df):,}   KDDTest+ rows: {len(test_df):,}")

    # ---- Step 2: preprocessing audit (actual counts, not assumptions) ----
    audit = {
        "missing_values_train": int(train_df[FEATURE_COLUMNS].isna().sum().sum()),
        "missing_values_test": int(test_df[FEATURE_COLUMNS].isna().sum().sum()),
        "duplicate_feature_label_rows_train": int(
            train_df.duplicated(subset=FEATURE_COLUMNS + ["label"]).sum()),
        "duplicate_feature_rows_train": int(
            train_df.duplicated(subset=FEATURE_COLUMNS).sum()),
        "duplicate_feature_label_rows_test": int(
            test_df.duplicated(subset=FEATURE_COLUMNS + ["label"]).sum()),
        "categorical_cardinality_train": {
            c: int(train_df[c].nunique()) for c in CATEGORICAL_COLUMNS},
        "categorical_values_only_in_test": {
            c: sorted(set(test_df[c]) - set(train_df[c]))
            for c in CATEGORICAL_COLUMNS},
        "constant_numeric_features_train": [
            c for c in NUMERIC_COLUMNS if train_df[c].nunique() <= 1],
        "encoding": "protocol_type/service/flag one-hot encoded "
                    "(handle_unknown='ignore'); numeric features median-"
                    "imputed and standardised; all preprocessing fitted "
                    "on training folds only.",
    }
    print("Preprocessing audit:", json.dumps(audit))

    X_full, y_full = train_df[FEATURE_COLUMNS], train_df["category"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["category"]
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full, y_full, test_size=0.20, stratify=y_full, random_state=SEED)
    y_tr_arr, y_val_arr = np.array(y_tr), np.array(y_val)

    preprocessor = make_preprocessor(FEATURE_COLUMNS)
    Z_tr = preprocessor.fit_transform(X_tr).astype(np.float32)
    Z_val = preprocessor.transform(X_val).astype(np.float32)
    transformed_names = list(preprocessor.get_feature_names_out())

    def original_feature(name):
        name = name.split("__", 1)[1]
        for col in sorted(FEATURE_COLUMNS, key=len, reverse=True):
            if name == col or name.startswith(col + "_"):
                return col
        raise ValueError(name)

    groups = np.array([original_feature(n) for n in transformed_names])

    # ---- Leakage audit: split first, oversampling on training fold only ----
    train_index = set(X_tr.index); val_index = set(X_val.index)
    over_idx_audit = oversample_indices(y_tr_arr)
    val_hashes = set(pd.util.hash_pandas_object(X_val, index=False))
    train_hashes = set(pd.util.hash_pandas_object(X_tr, index=False))
    oversampled_hashes = set(pd.util.hash_pandas_object(
        X_tr.iloc[over_idx_audit], index=False))
    leakage_audit = {
        "split_before_oversampling": True,
        "train_fold_rows": int(len(X_tr)),
        "validation_rows": int(len(X_val)),
        "index_overlap_train_validation": int(len(train_index & val_index)),
        "oversampled_training_rows": int(len(over_idx_audit)),
        "oversample_indices_within_training_fold": bool(
            over_idx_audit.min() >= 0 and over_idx_audit.max() < len(X_tr)),
        "validation_rows_matching_original_training_fold": int(
            len(val_hashes & train_hashes)),
        "validation_rows_matching_oversampled_training": int(
            len(val_hashes & oversampled_hashes)),
        "conclusion": (
            "Oversampling is applied after the train-validation split and "
            "only to training-fold rows. The number of validation rows "
            "whose exact feature tuple appears in training is identical "
            "before and after oversampling, so oversampling introduced "
            "no validation rows into training. A small number of exact "
            "feature duplicates exist naturally across the split in "
            "NSL-KDD itself."),
    }
    print("Leakage audit:", json.dumps(leakage_audit))

    # ---- Step 4a: feature rankings (training fold only) ----
    print("Ranking features (Random Forest importance + mutual information) ...")
    rank_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED)
    rank_model.fit(Z_tr, y_tr_arr)
    importance = (pd.Series(rank_model.feature_importances_)
                  .groupby(groups).sum().sort_values(ascending=False))
    sub_idx, _ = train_test_split(
        np.arange(len(X_tr)), train_size=30000, stratify=y_tr, random_state=SEED)
    X_sub = X_tr.iloc[sub_idx].copy()
    for col in CATEGORICAL_COLUMNS:
        X_sub[col] = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).fit_transform(X_sub[[col]])
    mi = mutual_info_classif(
        X_sub[FEATURE_COLUMNS].astype(float), y_tr.iloc[sub_idx],
        discrete_features=[c in CATEGORICAL_COLUMNS for c in FEATURE_COLUMNS],
        random_state=SEED)
    mi_ranking = pd.Series(mi, index=FEATURE_COLUMNS).sort_values(ascending=False)
    pd.DataFrame({"feature": importance.index,
                  "rf_importance": importance.values,
                  "mutual_information": mi_ranking.reindex(importance.index).values}
                 ).to_csv(OUTPUT_DIR / "feature_ranking.csv", index=False)
    del rank_model
    feature_selection_audit = {
        "importance_computed_on": "training fold only "
            f"({len(X_tr):,} rows of KDDTrain+)",
        "mutual_information_computed_on": "30,000-row stratified subsample "
            "of the training fold only",
        "validation_or_test_used_for_ranking": False,
        "conclusion": "Top-k feature sets were ranked without touching "
                      "validation or KDDTest+ data; validation was used "
                      "only to compare the resulting feature-set sizes.",
    }
    print("Feature-selection audit:", json.dumps(feature_selection_audit))

    # ---- Step 3: class-imbalance handling (RF200, all 41 features) ----
    print("Class-imbalance experiments ...")
    counts = pd.Series(y_tr_arr).value_counts()
    balanced_weights = {c: len(y_tr_arr) / (len(CLASSES) * counts[c]) for c in CLASSES}
    custom_weights = {c: balanced_weights[c] * m for c, m in
                      zip(CLASSES, [1, 1, 1, 5, 20])}
    over_idx = oversample_indices(y_tr_arr)
    balancing = {}
    _, balancing["none"] = fit_eval(
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "none")
    _, balancing["class_weight_balanced"] = fit_eval(
        RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               n_jobs=-1, random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "class_weight='balanced'")
    _, balancing["class_weight_balanced_subsample"] = fit_eval(
        RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "class_weight='balanced_subsample'")
    _, balancing["custom_weights_R2Lx5_U2Rx20"] = fit_eval(
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "custom weights R2L x5, U2R x20",
        sample_weight=pd.Series(y_tr_arr).map(custom_weights).values)
    _, balancing["oversample_capped"] = fit_eval(
        RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        Z_tr[over_idx], y_tr_arr[over_idx], Z_val, y_val_arr,
        "capped oversampling R2L/U2R to Probe count")
    # Highest validation macro F1; ties within 0.05 pp prefer simpler method.
    simplicity = ["class_weight_balanced", "none",
                  "class_weight_balanced_subsample",
                  "custom_weights_R2Lx5_U2Rx20", "oversample_capped"]
    best_bal_macro = max(m["macro_f1"] for m in balancing.values())
    chosen_balancing = next(
        name for name in simplicity
        if balancing[name]["macro_f1"] >= best_bal_macro - 0.0005)
    print(f"Chosen imbalance handling: {chosen_balancing}")
    pd.DataFrame([
        {"method": name, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
         "binary_attack_precision": m["binary_attack_precision"],
         "binary_attack_recall": m["binary_attack_recall"],
         "r2l_recall": m["per_class"]["R2L"]["recall"],
         "u2r_recall": m["per_class"]["U2R"]["recall"]}
        for name, m in balancing.items()]
    ).to_csv(OUTPUT_DIR / "balancing_experiments.csv", index=False)

    def training_matrix(Z, y):
        """Apply the chosen imbalance handling to a training matrix."""
        if chosen_balancing == "oversample_capped":
            idx = oversample_indices(np.array(y))
            return Z[idx], np.array(y)[idx], None
        if chosen_balancing == "custom_weights_R2Lx5_U2Rx20":
            return Z, np.array(y), pd.Series(y).map(custom_weights).values
        return Z, np.array(y), None

    def rf_class_weight():
        return {"class_weight_balanced": "balanced",
                "class_weight_balanced_subsample": "balanced_subsample"}.get(
                    chosen_balancing)

    Z_bal, y_bal, sample_weight = training_matrix(Z_tr, y_tr_arr)

    # ---- Step 4b: feature-set sizes with chosen balancing ----
    print("Feature-selection experiments ...")
    feature_experiments = {"all_41": balancing[chosen_balancing]}
    for k in [30, 20, 15, 10]:
        keep = np.isin(groups, importance.index[:k])
        _, feature_experiments[f"top_{k}_rf_importance"] = fit_eval(
            RandomForestClassifier(n_estimators=200,
                                   class_weight=rf_class_weight(),
                                   n_jobs=-1, random_state=SEED),
            Z_bal[:, keep], y_bal, Z_val[:, keep], y_val_arr,
            f"top {k} features (RF importance)", sample_weight=sample_weight)
    keep = np.isin(groups, mi_ranking.index[:20])
    _, feature_experiments["top_20_mutual_information"] = fit_eval(
        RandomForestClassifier(n_estimators=200, class_weight=rf_class_weight(),
                               n_jobs=-1, random_state=SEED),
        Z_bal[:, keep], y_bal, Z_val[:, keep], y_val_arr,
        "top 20 features (mutual information)", sample_weight=sample_weight)
    # Smallest RF-importance set within 0.10 pp of all-41 macro F1, else all 41.
    selected_features = list(FEATURE_COLUMNS)
    for k in [10, 15, 20, 30]:
        if (feature_experiments[f"top_{k}_rf_importance"]["macro_f1"]
                >= feature_experiments["all_41"]["macro_f1"] - 0.0010):
            selected_features = list(importance.index[:k])
            break
    print(f"Selected features: {len(selected_features)} of 41")
    pd.DataFrame([
        {"feature_set": name, "macro_f1": m["macro_f1"],
         "accuracy": m["accuracy"],
         "binary_attack_recall": m["binary_attack_recall"]}
        for name, m in feature_experiments.items()]
    ).to_csv(OUTPUT_DIR / "feature_selection.csv", index=False)

    keep_cols = np.isin(groups, selected_features)
    Z_bal_sel, Z_val_sel = Z_bal[:, keep_cols], Z_val[:, keep_cols]
    y_bal_enc = np.array([CLASSES.index(c) for c in y_bal])

    # ---- Context baselines (original comparison) ----
    print("Context baselines ...")
    validation = {}
    _, validation["Decision Tree"] = fit_eval(
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "Decision Tree (balanced)")
    _, validation["Logistic Regression"] = fit_eval(
        LogisticRegression(max_iter=1000, class_weight="balanced",
                           random_state=SEED),
        Z_tr, y_tr_arr, Z_val, y_val_arr, "Logistic Regression (balanced)")

    # ---- Step 5: bounded randomized hyperparameter search ----
    rng = np.random.RandomState(SEED)
    # Consume the same draws used for oversampling so the search is stable.
    _ = oversample_indices(y_tr_arr)

    rf_configs = [dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
                       min_samples_split=2, max_features="sqrt",
                       class_weight=None)]
    for _ in range(6):
        depth = [None, 16, 24, 32][rng.randint(4)]
        rf_configs.append(dict(
            n_estimators=int([200, 300, 400, 600][rng.randint(4)]),
            max_depth=depth,
            min_samples_leaf=int([1, 2, 4][rng.randint(3)]),
            min_samples_split=int([2, 5][rng.randint(2)]),
            max_features=["sqrt", "log2", 0.3][rng.randint(3)],
            class_weight=[None, "balanced"][rng.randint(2)]))
    xgb_configs = [dict(n_estimators=400, learning_rate=0.08, max_depth=6,
                        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                        reg_alpha=0.0, min_child_weight=1)]
    for _ in range(5):
        xgb_configs.append(dict(
            n_estimators=int([300, 400, 500, 700][rng.randint(4)]),
            learning_rate=float(round(10 ** rng.uniform(np.log10(0.03), np.log10(0.12)), 4)),
            max_depth=int([4, 5, 6, 7, 8, 9][rng.randint(6)]),
            subsample=float(round(rng.uniform(0.7, 1.0), 3)),
            colsample_bytree=float(round(rng.uniform(0.6, 1.0), 3)),
            reg_lambda=float(round(10 ** rng.uniform(np.log10(0.5), np.log10(10)), 3)),
            reg_alpha=float(round(rng.uniform(0, 1), 3)),
            min_child_weight=int([1, 3, 5, 10][rng.randint(4)])))
    lgb_configs = [dict(n_estimators=500, learning_rate=0.05, num_leaves=63,
                        max_depth=-1, subsample=0.9, colsample_bytree=0.9,
                        reg_lambda=0.0, reg_alpha=0.0, min_child_samples=20)]
    for _ in range(5):
        lgb_configs.append(dict(
            n_estimators=int([300, 500, 700, 900][rng.randint(4)]),
            learning_rate=float(round(10 ** rng.uniform(np.log10(0.03), np.log10(0.12)), 4)),
            num_leaves=int([31, 63, 127, 255][rng.randint(4)]),
            max_depth=int([-1, 6, 8, 10, 12][rng.randint(5)]),
            subsample=float(round(rng.uniform(0.7, 1.0), 3)),
            colsample_bytree=float(round(rng.uniform(0.6, 1.0), 3)),
            reg_lambda=float(round(rng.uniform(0, 10), 3)),
            reg_alpha=float(round(rng.uniform(0, 1), 3)),
            min_child_samples=int([10, 20, 30, 50][rng.randint(4)])))

    tuning = {"Random Forest": [], "XGBoost": [], "LightGBM": []}
    best = {}  # name -> (config, metrics, fitted estimator on validation fold)

    print("Tuning Random Forest ...")
    for i, cfg in enumerate(rf_configs):
        model, metrics = fit_eval(
            RandomForestClassifier(n_jobs=-1, random_state=SEED, **cfg),
            Z_bal_sel, y_bal, Z_val_sel, y_val_arr, f"RF config {i}",
            sample_weight=sample_weight)
        tuning["Random Forest"].append({"config": cfg, "metrics": slim(metrics)})
        if "Random Forest" not in best or metrics["macro_f1"] > best["Random Forest"][1]["macro_f1"]:
            best["Random Forest"] = (cfg, metrics, model)
        else:
            del model

    print("Tuning XGBoost ...")
    for i, cfg in enumerate(xgb_configs):
        model, metrics = fit_eval(
            XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED,
                          eval_metric="mlogloss", **cfg),
            Z_bal_sel, y_bal_enc, Z_val_sel, y_val_arr, f"XGBoost config {i}",
            sample_weight=sample_weight, encoded=True)
        tuning["XGBoost"].append({"config": cfg, "metrics": slim(metrics)})
        if "XGBoost" not in best or metrics["macro_f1"] > best["XGBoost"][1]["macro_f1"]:
            best["XGBoost"] = (cfg, metrics, model)
        else:
            del model

    print("Tuning LightGBM ...")
    for i, cfg in enumerate(lgb_configs):
        model, metrics = fit_eval(
            LGBMClassifier(n_jobs=-1, random_state=SEED, verbose=-1,
                           subsample_freq=1, **cfg),
            Z_bal_sel, y_bal_enc, Z_val_sel, y_val_arr, f"LightGBM config {i}",
            sample_weight=sample_weight, encoded=True)
        tuning["LightGBM"].append({"config": cfg, "metrics": slim(metrics)})
        if "LightGBM" not in best or metrics["macro_f1"] > best["LightGBM"][1]["macro_f1"]:
            best["LightGBM"] = (cfg, metrics, model)
        else:
            del model

    for name in ["Random Forest", "XGBoost", "LightGBM"]:
        validation[name] = best[name][1]
    pd.DataFrame([
        {"model": name, "config_index": i, "macro_f1": entry["metrics"]["macro_f1"],
         "accuracy": entry["metrics"]["accuracy"],
         "binary_attack_recall": entry["metrics"]["binary_attack_recall"],
         "config": json.dumps(entry["config"], default=str)}
        for name, entries in tuning.items() for i, entry in enumerate(entries)]
    ).to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)

    # ---- Step 6: model selection (validation only) ----
    candidates = ["Random Forest", "XGBoost", "LightGBM"]
    top_macro = max(best[name][1]["macro_f1"] for name in candidates)
    # Ties within 0.10 pp: prefer lighter Windows installation.
    selected_name = next(
        name for name in ["Random Forest", "LightGBM", "XGBoost"]
        if best[name][1]["macro_f1"] >= top_macro - 0.0010)
    selected_config = best[selected_name][0]
    print(f"Selected model: {selected_name} "
          f"(validation macro F1 {best[selected_name][1]['macro_f1']*100:.3f}%)")
    print(f"Selected config: {selected_config}")

    # ---- Stratified 5-fold CV confirmation (KDDTrain+ only) ----
    # Preprocessing, feature ranking/selection and oversampling are all
    # recomputed inside each fold. KDDTest+ is not involved.
    print("Stratified 5-fold cross-validation of leading configurations ...")
    cv_candidates = {
        "XGBoost": ("xgboost", best["XGBoost"][0]),
        "Random Forest": ("rf", best["Random Forest"][0]),
    }
    cv_results = {name: [] for name in cv_candidates}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    k_features = len(selected_features)
    for fold, (fold_train_idx, fold_val_idx) in enumerate(
            skf.split(X_full, y_full), start=1):
        X_ftr, X_fval = X_full.iloc[fold_train_idx], X_full.iloc[fold_val_idx]
        y_ftr = np.array(y_full)[fold_train_idx]
        y_fval = np.array(y_full)[fold_val_idx]
        fold_pre = make_preprocessor(FEATURE_COLUMNS)
        Z_ftr = fold_pre.fit_transform(X_ftr).astype(np.float32)
        Z_fval = fold_pre.transform(X_fval).astype(np.float32)
        fold_names = list(fold_pre.get_feature_names_out())
        fold_groups = np.array([original_feature(n) for n in fold_names])
        fold_rank = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1,
            random_state=SEED)
        fold_rank.fit(Z_ftr, y_ftr)
        fold_importance = (pd.Series(fold_rank.feature_importances_)
                           .groupby(fold_groups).sum()
                           .sort_values(ascending=False))
        del fold_rank
        fold_keep = np.isin(fold_groups, fold_importance.index[:k_features])
        fold_over = oversample_indices(y_ftr)
        Z_ftr_bal = Z_ftr[fold_over][:, fold_keep]
        y_ftr_bal = y_ftr[fold_over]
        for name, (kind, cfg) in cv_candidates.items():
            if kind == "xgboost":
                estimator = XGBClassifier(
                    tree_method="hist", n_jobs=-1, random_state=SEED,
                    eval_metric="mlogloss", **cfg)
                estimator.fit(Z_ftr_bal,
                              np.array([CLASSES.index(c) for c in y_ftr_bal]))
                fold_pred = np.array(
                    [CLASSES[i] for i in estimator.predict(Z_fval[:, fold_keep])])
            else:
                estimator = RandomForestClassifier(
                    n_jobs=-1, random_state=SEED, **cfg)
                estimator.fit(Z_ftr_bal, y_ftr_bal)
                fold_pred = estimator.predict(Z_fval[:, fold_keep])
            fold_metrics = evaluate_predictions(y_fval, fold_pred)
            cv_results[name].append({
                "fold": fold,
                "macro_f1": fold_metrics["macro_f1"],
                "accuracy": fold_metrics["accuracy"],
                "binary_attack_recall": fold_metrics["binary_attack_recall"],
                "binary_attack_precision": fold_metrics["binary_attack_precision"],
                "selected_features": list(fold_importance.index[:k_features]),
            })
            print(f"  CV fold {fold} {name}: macro F1="
                  f"{fold_metrics['macro_f1']*100:.3f}% attack recall="
                  f"{fold_metrics['binary_attack_recall']*100:.3f}%", flush=True)
            del estimator
    cv_summary = {}
    for name, folds in cv_results.items():
        macro = np.array([f["macro_f1"] for f in folds])
        recall = np.array([f["binary_attack_recall"] for f in folds])
        cv_summary[name] = {
            "macro_f1_mean": float(macro.mean()),
            "macro_f1_std": float(macro.std(ddof=1)),
            "binary_attack_recall_mean": float(recall.mean()),
            "binary_attack_recall_std": float(recall.std(ddof=1)),
            "folds": folds,
        }
        print(f"CV {name}: macro F1 {macro.mean()*100:.3f} +/- "
              f"{macro.std(ddof=1)*100:.3f}%, attack recall "
              f"{recall.mean()*100:.3f} +/- {recall.std(ddof=1)*100:.3f}%")
    pd.DataFrame([
        {"model": name, "fold": f["fold"], "macro_f1": f["macro_f1"],
         "accuracy": f["accuracy"],
         "binary_attack_recall": f["binary_attack_recall"],
         "binary_attack_precision": f["binary_attack_precision"]}
        for name, folds in cv_results.items() for f in folds]
    ).to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    # Research-integrity protocol: the improved XGBoost is the final
    # candidate. Its configuration and (below) the alert threshold are
    # frozen based only on validation / 5-fold CV results, before the
    # final KDDTest+ evaluation. CV is reported as confirmation
    # evidence; the candidate is not swapped after seeing test results.
    assert selected_name == "XGBoost", (
        f"Validation selection chose {selected_name}, not XGBoost; "
        "stopping rather than silently changing the frozen candidate.")
    print(f"Frozen final candidate: {selected_name} {selected_config}")

    # ---- Step 7: threshold tuning on validation probabilities ----
    val_model = best[selected_name][2]
    val_proba = val_model.predict_proba(Z_val_sel)
    val_classes = [CLASSES[int(c)] if isinstance(c, (int, np.integer)) else str(c)
                   for c in val_model.classes_]
    _, p_attack_val = threshold_predictions(val_proba, val_classes, 0.5)
    binary_true = (y_val_arr != "Normal").astype(int)
    threshold_curve = []
    for thr in np.round(np.arange(0.01, 0.96, 0.01), 2):
        binary_pred = (p_attack_val >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            binary_true, binary_pred, average="binary", zero_division=0)
        f2 = 5 * p * r / (4 * p + r) if (p + r) else 0.0
        threshold_curve.append({"threshold": float(thr), "precision": float(p),
                                "recall": float(r), "f1": float(f1),
                                "f2": float(f2)})
    chosen = max(threshold_curve, key=lambda d: d["f2"])
    threshold = float(chosen["threshold"])
    print(f"Chosen alert threshold: {threshold:.2f} "
          f"(validation attack precision {chosen['precision']*100:.3f}%, "
          f"recall {chosen['recall']*100:.3f}%, F2 {chosen['f2']*100:.3f}%)")
    pd.DataFrame(threshold_curve).to_csv(
        OUTPUT_DIR / "threshold_analysis.csv", index=False)
    val_thresholded_pred, _ = threshold_predictions(val_proba, val_classes, threshold)
    validation_thresholded = evaluate_predictions(y_val_arr, val_thresholded_pred)
    del best

    # Freeze the full candidate configuration BEFORE any KDDTest+
    # evaluation, and record it as evidence of the protocol.
    frozen_config = {
        "candidate_model": selected_name,
        "hyperparameters": {k: (str(v) if v is None else v)
                            for k, v in selected_config.items()},
        "selected_features": selected_features,
        "preprocessing": "median imputation + standard scaling (numeric); "
                         "mode imputation + one-hot encoding "
                         "(protocol_type/service/flag)",
        "imbalance_handling": chosen_balancing,
        "alert_threshold": threshold,
        "selection_basis": "Stratified 20% validation split of KDDTrain+ "
                           "(seed 42) and stratified 5-fold CV on "
                           "KDDTrain+ only",
        "protocol_note": "Candidate configuration and alert threshold "
                         "were frozen based only on validation / 5-fold "
                         "CV results, before the final KDDTest+ "
                         "evaluation. KDDTest+ was used once for final "
                         "unbiased evaluation and did not influence "
                         "model, feature, oversampling or threshold "
                         "selection. Baseline vs improved test "
                         "comparison is reporting only.",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(OUTPUT_DIR / "frozen_config.json", "w", encoding="utf-8") as fh:
        json.dump(frozen_config, fh, indent=2)
    print("Frozen configuration recorded in outputs/frozen_config.json")

    # ---- Step 8: final training on full KDDTrain+ and one test evaluation ----
    print(f"Retraining {selected_name} on full KDDTrain+ ...")
    final_preprocessor = make_preprocessor(selected_features)
    Z_full = final_preprocessor.fit_transform(X_full).astype(np.float32)
    Z_full_bal, y_full_bal, full_sample_weight = training_matrix(
        Z_full, np.array(y_full))
    if selected_name == "Random Forest":
        final_estimator = RandomForestClassifier(
            n_jobs=-1, random_state=SEED, **selected_config)
        final_estimator.fit(Z_full_bal, y_full_bal,
                            sample_weight=full_sample_weight)
        final_classes = list(final_estimator.classes_)
    elif selected_name == "XGBoost":
        final_estimator = XGBClassifier(
            tree_method="hist", n_jobs=-1, random_state=SEED,
            eval_metric="mlogloss", **selected_config)
        final_estimator.fit(
            Z_full_bal, np.array([CLASSES.index(c) for c in y_full_bal]),
            sample_weight=full_sample_weight)
        final_classes = [CLASSES[i] for i in final_estimator.classes_]
    else:
        final_estimator = LGBMClassifier(
            n_jobs=-1, random_state=SEED, verbose=-1, subsample_freq=1,
            **selected_config)
        final_estimator.fit(
            Z_full_bal, np.array([CLASSES.index(c) for c in y_full_bal]),
            sample_weight=full_sample_weight)
        final_classes = [CLASSES[i] for i in final_estimator.classes_]
    # Note: XGBoost/LightGBM were trained on integer-encoded labels, so
    # their classes_ are 0-4; ids_core maps them back to CLASSES order
    # using the bundle's "classes" entry.
    final_pipeline = Pipeline([("preprocessor", final_preprocessor),
                               ("classifier", final_estimator)])
    bundle = {
        "pipeline": final_pipeline,
        "threshold": threshold,
        "model_name": selected_name,
        "selected_features": selected_features,
        "classes": final_classes,
    }

    test_proba = final_pipeline.predict_proba(X_test)
    test_pred, _ = threshold_predictions(test_proba, final_classes, threshold)
    test_metrics = evaluate_predictions(y_test, test_pred)
    test_argmax_pred = np.array(
        [final_classes[i] for i in test_proba.argmax(axis=1)])
    test_argmax_metrics = evaluate_predictions(y_test, test_argmax_pred)
    print(f"KDDTest+ (threshold {threshold:.2f}): "
          f"accuracy={test_metrics['accuracy']*100:.2f}% "
          f"macro F1={test_metrics['macro_f1']*100:.2f}% "
          f"attack recall={test_metrics['binary_attack_recall']*100:.2f}% "
          f"attack precision={test_metrics['binary_attack_precision']*100:.2f}%")
    print(classification_report(y_test, test_pred, labels=CLASSES, zero_division=0))

    # Original baseline reference (comparison only; not used for selection):
    # Random Forest 300 trees, class_weight='balanced', all 41 features,
    # argmax prediction, trained on full KDDTrain+.
    print("Re-evaluating original baseline for comparison ...")
    baseline_preprocessor = make_preprocessor(FEATURE_COLUMNS)
    Z_base_full = baseline_preprocessor.fit_transform(X_full).astype(np.float32)
    baseline_model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED)
    baseline_model.fit(Z_base_full, np.array(y_full))
    Z_base_test = baseline_preprocessor.transform(X_test).astype(np.float32)
    baseline_pred = baseline_model.predict(Z_base_test)
    baseline_metrics = evaluate_predictions(y_test, baseline_pred)
    print(f"Baseline KDDTest+: accuracy={baseline_metrics['accuracy']*100:.2f}% "
          f"macro F1={baseline_metrics['macro_f1']*100:.2f}% "
          f"attack recall={baseline_metrics['binary_attack_recall']*100:.2f}%")
    del baseline_model, Z_base_full, Z_base_test

    # ---- Unseen-attack analysis (analysis only; no tuning on test) ----
    train_labels = set(train_df["label"].unique())
    analysis_df = test_df[["label", "category"]].copy()
    analysis_df["prediction"] = test_pred
    analysis_df["seen_in_training"] = analysis_df["label"].isin(train_labels)
    analysis_df["detected_as_attack"] = analysis_df["prediction"] != "Normal"
    analysis_df["correct_category"] = (
        analysis_df["prediction"] == analysis_df["category"])
    per_attack = (
        analysis_df.groupby(["label", "category", "seen_in_training"])
        .agg(support=("label", "size"),
             detection_rate=("detected_as_attack", "mean"),
             correct_category_rate=("correct_category", "mean"))
        .reset_index()
        .sort_values(["seen_in_training", "support"], ascending=[True, False])
    )
    per_attack.to_csv(OUTPUT_DIR / "unseen_attack_analysis.csv", index=False)
    attack_rows = analysis_df[analysis_df["category"] != "Normal"]
    unseen_summary = {}
    for seen_flag, label in [(True, "seen_attack_types"),
                             (False, "unseen_attack_types")]:
        subset = attack_rows[attack_rows["seen_in_training"] == seen_flag]
        unseen_summary[label] = {
            "attack_types": sorted(subset["label"].unique().tolist()),
            "support": int(len(subset)),
            "detection_rate": float(subset["detected_as_attack"].mean())
            if len(subset) else None,
            "correct_category_rate": float(subset["correct_category"].mean())
            if len(subset) else None,
            "missed_attacks": int((~subset["detected_as_attack"]).sum()),
        }
    total_missed = int((~attack_rows["detected_as_attack"]).sum())
    unseen_summary["missed_attacks_total"] = total_missed
    unseen_summary["missed_from_unseen_types_pct"] = float(
        unseen_summary["unseen_attack_types"]["missed_attacks"]
        / total_missed * 100) if total_missed else 0.0
    unseen_summary["per_attack_type"] = per_attack.to_dict("records")
    class_shift = {}
    for cls in CLASSES:
        train_pct = float((train_df["category"] == cls).mean() * 100)
        test_pct = float((test_df["category"] == cls).mean() * 100)
        class_shift[cls] = {"train_pct": train_pct, "test_pct": test_pct,
                            "difference_pp": test_pct - train_pct}
    unseen_summary["class_distribution_shift"] = class_shift
    print("Unseen-attack analysis:", json.dumps(
        {k: v for k, v in unseen_summary.items()
         if k != "per_attack_type"}, default=str))

    # Confusion analysis of the baseline (counts + row percentages).
    cm = np.array(baseline_metrics["confusion_matrix"])
    confusion_analysis = {}
    for i, cls in enumerate(CLASSES):
        row_total = int(cm[i].sum())
        confusion_analysis[cls] = {
            "support": row_total,
            "correct": int(cm[i, i]),
            "predicted_as_normal": int(cm[i, CLASSES.index("Normal")]),
            "predicted_as_normal_pct": float(cm[i, CLASSES.index("Normal")] / row_total * 100),
            "row_percentages": {
                CLASSES[j]: float(cm[i, j] / row_total * 100)
                for j in range(len(CLASSES))},
        }

    # Sample CSV + demo pool (same seed/rows as the original project).
    sample = (
        test_df.groupby("category", group_keys=False)
        .apply(lambda g: g.sample(n=min(24, len(g)), random_state=SEED))
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )
    sample[FEATURE_COLUMNS].to_csv(BASE_DIR / "sample_traffic.csv", index=False)
    pd.DataFrame(
        {"row_id": range(1, len(sample) + 1),
         "true_label": sample["label"], "true_category": sample["category"]}
    ).to_csv(BASE_DIR / "sample_traffic_expected.csv", index=False)
    demo_pool = test_df.sample(n=1000, random_state=SEED)[FEATURE_COLUMNS]
    demo_pool.to_csv(DATA_DIR / "demo_pool.csv", index=False)

    # In-process sample prediction check with the freshly trained bundle
    # (does not load the saved model file).
    sample_results = predict_dataframe(bundle, sample[FEATURE_COLUMNS])
    sample_check = {
        "rows": int(len(sample_results)),
        "predicted_counts": {k: int(v) for k, v in
                             sample_results["prediction"].value_counts().items()},
        "attacks_detected": int(sample_results["is_attack"].sum()),
    }
    print("Sample CSV in-process check:", sample_check)

    joblib.dump(bundle, MODEL_DIR / "ids_model.joblib", compress=3)

    comparison = pd.DataFrame([
        {"model": name, "accuracy": m["accuracy"],
         "macro_precision": m["macro_precision"],
         "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
         "weighted_f1": m["weighted_f1"]}
        for name, m in validation.items()]
    ).sort_values("macro_f1", ascending=False)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(test_metrics["per_class"]).T.to_csv(
        OUTPUT_DIR / "classification_report.csv")
    pd.DataFrame(test_metrics["confusion_matrix"], index=CLASSES,
                 columns=CLASSES).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    pd.DataFrame([
        {"metric": key, "baseline": baseline_metrics[key],
         "improved": test_metrics[key]}
        for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "weighted_f1", "binary_accuracy",
                    "binary_attack_precision", "binary_attack_recall",
                    "binary_attack_f1"]]
    ).to_csv(OUTPUT_DIR / "baseline_vs_improved.csv", index=False)

    metrics = {
        "project": "AI-Based Network Intrusion Detection and Security Monitoring System",
        "dataset": "NSL-KDD (KDDTrain+ / KDDTest+), Canadian Institute for Cybersecurity, University of New Brunswick",
        "dataset_url": "https://www.unb.ca/cic/datasets/nsl.html",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_class_counts": {k: int(v) for k, v in
                               train_df["category"].value_counts().items()},
        "test_class_counts": {k: int(v) for k, v in
                              test_df["category"].value_counts().items()},
        "selection_criterion": (
            "Highest macro F1-score on a stratified 20% validation split of "
            "KDDTrain+ (seed 42); ties within 0.10 percentage points prefer "
            "the lighter Windows installation (Random Forest, then "
            "LightGBM, then XGBoost). KDDTest+ was not used for training, "
            "tuning, feature selection, threshold selection or model "
            "selection."),
        "best_model": selected_name,
        "selected_config": {k: (str(v) if v is None else v)
                            for k, v in selected_config.items()},
        "chosen_balancing": chosen_balancing,
        "selected_features": selected_features,
        "alert_threshold": threshold,
        "threshold_selection": {
            "rule": "Maximise validation F2 score (recall weighted twice "
                    "precision) over thresholds 0.01-0.95 on P(attack)",
            "validation_at_threshold": chosen,
            "validation_at_0_50": next(
                d for d in threshold_curve if d["threshold"] == 0.5),
        },
        "preprocessing_audit": audit,
        "leakage_audit": leakage_audit,
        "feature_selection_audit": feature_selection_audit,
        "cross_validation": cv_summary,
        "frozen_config": frozen_config,
        "unseen_attack_analysis": unseen_summary,
        "tuning_ranges": {
            "Random Forest": "7 configs: n_estimators 200-600, max_depth "
                "none/16/24/32, min_samples_leaf 1/2/4, "
                "min_samples_split 2/5, max_features sqrt/log2/0.3, "
                "class_weight none/balanced",
            "XGBoost": "6 configs: learning_rate 0.03-0.12, n_estimators "
                "300-700, max_depth 4-9, subsample 0.7-1.0, "
                "colsample_bytree 0.6-1.0, reg_lambda 0.5-10, "
                "reg_alpha 0-1, min_child_weight 1-10",
            "LightGBM": "6 configs: learning_rate 0.03-0.12, "
                "n_estimators 300-900, num_leaves 31-255, max_depth "
                "-1/6/8/10/12, subsample 0.7-1.0, colsample_bytree "
                "0.6-1.0, reg_lambda 0-10, reg_alpha 0-1, "
                "min_child_samples 10-50",
        },
        "baseline_confusion_analysis": confusion_analysis,
        "balancing_experiments": {k: slim(v) for k, v in balancing.items()},
        "feature_selection_experiments": {
            k: slim(v) for k, v in feature_experiments.items()},
        "feature_ranking_rf_importance": {
            k: float(v) for k, v in importance.items()},
        "feature_ranking_mutual_information": {
            k: float(v) for k, v in mi_ranking.items()},
        "tuning": tuning,
        "validation": {name: slim(m) for name, m in validation.items()},
        "validation_thresholded_selected": slim(validation_thresholded),
        "official_test": test_metrics,
        "official_test_argmax": slim(test_argmax_metrics),
        "baseline_official_test": baseline_metrics,
        "sample_csv_check": sample_check,
        "classes": CLASSES,
        "feature_columns": FEATURE_COLUMNS,
        "runtime_seconds": round(time.time() - started, 1),
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)

    save_charts(comparison, test_metrics,
                train_df["category"].value_counts(),
                test_df["category"].value_counts(),
                importance, threshold_curve, threshold)
    print(f"Saved model bundle, metrics, charts and sample files. "
          f"Total runtime {time.time()-started:.0f}s.")


if __name__ == "__main__":
    main()
