"""Run the LendingClub analysis described in the capstone proposal.

The main run uses about 200,000 loans. Set CAPSTONE_FAST_MODE=1 for a smaller
test run.
"""

import json
import os
from pathlib import Path

import kagglehub
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

try:
    import shap
    import xgboost as xgb
except ImportError as exc:
    raise ImportError(
        "This analysis needs xgboost and shap. Install the requirements first: "
        "python -m pip install -r requirements.txt"
    ) from exc

RNG_SEED = 42
CHUNK_SIZE = 100_000
FAST_MODE = os.environ.get("CAPSTONE_FAST_MODE", "0") == "1"
FAST_LIMITS = {"train": 25_000, "val": 10_000, "test": 15_000}
FULL_LIMITS = {"train": 120_000, "val": 35_000, "test": 45_000}
CV_SPLITS = 3
BOOTSTRAP_SAMPLES = 1_000
SHAP_SAMPLE_SIZE = 20_000
INTEREST_FACTOR = 0.45
NLP_MIN_NONEMPTY = 0.40

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ("analysis_outputs_fast" if FAST_MODE else "analysis_outputs")
FIG_DIR = OUTPUT_DIR / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

USECOLS = [
    "loan_amnt", "term", "int_rate", "annual_inc", "dti", "emp_length",
    "open_acc", "pub_rec", "home_ownership", "purpose", "issue_d",
    "loan_status", "desc", "recoveries",
    "total_rec_int",
]
NUMERIC = [
    "loan_amnt", "term", "int_rate", "annual_inc", "dti", "emp_length",
    "open_acc", "pub_rec",
]
CATEG = ["home_ownership", "purpose"]
DEFAULT_STATUSES = {
    "Charged Off",
    "Does not meet the credit policy. Status:Charged Off",
}
PAID_STATUSES = {
    "Fully Paid", "Does not meet the credit policy. Status:Fully Paid",
}
THRESHOLDS = np.arange(0.01, 1.00, 0.01)


def find_accepted_csv(dataset_path):
    candidates = []
    for root, _, files in os.walk(dataset_path):
        for filename in files:
            lower = filename.lower()
            if "accepted" in lower and lower.endswith((".csv", ".csv.gz")):
                candidates.append(Path(root) / filename)
    if not candidates:
        raise FileNotFoundError(f"Accepted-loan CSV not found in: {dataset_path}")
    return next((path for path in candidates if path.suffix == ".gz"), candidates[0])


def parse_number(series):
    return pd.to_numeric(
        series.astype("string").str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )


def clean_chunk(chunk):
    chunk = chunk[chunk["loan_status"].isin(DEFAULT_STATUSES | PAID_STATUSES)].copy()
    chunk["default"] = chunk["loan_status"].isin(DEFAULT_STATUSES).astype("int8")
    chunk["issue_d"] = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
    chunk["term"] = parse_number(chunk["term"])
    chunk["int_rate"] = parse_number(chunk["int_rate"])
    chunk["emp_length"] = parse_number(
        chunk["emp_length"].replace({"< 1 year": "0", "10+ years": "10"})
    )
    for column in [
        "loan_amnt", "annual_inc", "dti", "open_acc", "pub_rec", "recoveries",
        "total_rec_int",
    ]:
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
    chunk = chunk.dropna(subset=["issue_d", "loan_amnt", "term", "int_rate"])
    chunk = chunk[(chunk["annual_inc"] > 0) & chunk["dti"].between(0, 100)]
    chunk["home_ownership"] = chunk["home_ownership"].fillna("UNKNOWN").astype("category")
    chunk["purpose"] = chunk["purpose"].fillna("unknown").astype("category")
    chunk["desc"] = chunk["desc"].fillna("").astype("string")
    return chunk


def split_name(year):
    return np.select(
        [year <= 2015, year == 2016, year >= 2017],
        ["train", "val", "test"],
        default="drop",
    )


def load_clean_data(csv_path):
    parts = []
    raw_rows = resolved_rows = 0
    reader = pd.read_csv(csv_path, usecols=USECOLS, chunksize=CHUNK_SIZE, low_memory=False)
    print("Reading and cleaning the data...")
    for chunk_number, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        cleaned = clean_chunk(chunk)
        resolved_rows += len(cleaned)
        cleaned["_split"] = split_name(cleaned["issue_d"].dt.year)
        cleaned = cleaned[cleaned["_split"] != "drop"]

        parts.append(cleaned)

        if chunk_number % 5 == 0:
            print(f"Read {raw_rows:,} rows; kept {resolved_rows:,} resolved loans")

    if not parts:
        raise ValueError("No usable loans remained after cleaning.")
    data = pd.concat(parts, ignore_index=True)
    limits = FAST_LIMITS if FAST_MODE else FULL_LIMITS
    sampled = []
    for split, limit in limits.items():
        group = data[data["_split"] == split]
        if len(group) <= limit:
            sampled.append(group)
            continue
        # Sample across months while keeping a similar default rate.
        sampled.append(
            group.groupby(
                [group["issue_d"].dt.to_period("M"), "default"],
                observed=True,
                group_keys=False,
            ).sample(frac=limit / len(group), random_state=RNG_SEED)
        )
    data = pd.concat(sampled, ignore_index=True).drop(columns="_split")
    data = data.sort_values("issue_d").reset_index(drop=True)
    print(f"Raw rows: {raw_rows:,}; sampled rows: {len(data):,}")
    return data


def prepare_features(data, train_mask):
    processed = data.copy()
    cleaning_parameters = {}
    for column in NUMERIC:
        train_values = processed.loc[train_mask, column]
        median = float(train_values.median())
        lower = float(train_values.quantile(0.001))
        upper = float(train_values.quantile(0.999))
        cleaning_parameters[column] = {"median": median, "lower": lower, "upper": upper}
        processed[column] = processed[column].fillna(median).clip(lower, upper)
    processed["emp_length_was_missing"] = data["emp_length"].isna().astype("int8")

    train_dummies = pd.get_dummies(processed.loc[train_mask, CATEG], drop_first=True, dtype="int8")
    all_dummies = pd.get_dummies(processed[CATEG], drop_first=True, dtype="int8")
    all_dummies = all_dummies.reindex(columns=train_dummies.columns, fill_value=0)
    features = pd.concat(
        [processed[NUMERIC + ["emp_length_was_missing"]], all_dummies], axis=1
    ).astype("float32")
    return processed, features, cleaning_parameters


def portfolio_profit(y_true, probabilities, threshold, gain, loss, reject_cost):
    approve = probabilities < threshold
    return float(
        gain[approve & (y_true == 0)].sum()
        + loss[approve & (y_true == 1)].sum()
        + reject_cost[(~approve) & (y_true == 0)].sum()
    )


def scan_profit(y_true, probabilities, gain, loss, reject_cost):
    profits = np.array([
        portfolio_profit(y_true, probabilities, threshold, gain, loss, reject_cost)
        for threshold in THRESHOLDS
    ])
    best_index = int(np.argmax(profits))
    return float(THRESHOLDS[best_index]), float(profits[best_index]), profits


def chronological_cv_score(builder, parameters, features, target):
    scores = []
    splitter = TimeSeriesSplit(n_splits=CV_SPLITS)
    for fold, (fit_idx, score_idx) in enumerate(splitter.split(features), start=1):
        model = builder(parameters, target[fit_idx])
        fit_model(model, features[fit_idx], target[fit_idx])
        score = roc_auc_score(target[score_idx], model.predict_proba(features[score_idx])[:, 1])
        scores.append(score)
        print(f"    fold {fold}: AUC={score:.4f}")
    return float(np.mean(scores))


def fit_model(model, features, target):
    if model.__class__.__module__.startswith("xgboost"):
        split = max(1, int(len(features) * 0.85))
        model.fit(
            features[:split], target[:split],
            eval_set=[(features[split:], target[split:])],
            verbose=False,
        )
    else:
        model.fit(features, target)
    return model


def tune_model(name, builder, grid, features, target):
    best_parameters = None
    best_score = -np.inf
    print(f"\n{name}: time-based cross-validation")
    for parameters in ParameterGrid(grid):
        print("  Parameters:", parameters)
        score = chronological_cv_score(builder, parameters, features, target)
        if score > best_score:
            best_score, best_parameters = score, parameters
    print(f"{name}: best CV AUC={best_score:.4f}, parameters={best_parameters}")
    return best_parameters, best_score


def extract_shap_values(explainer, values):
    shap_values = explainer.shap_values(values)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    return shap_values


def make_prefit_calibrator(model):
    if FrozenEstimator is not None:
        return CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    return CalibratedClassifierCV(model, method="sigmoid", cv="prefit")


cached_dataset_path = Path.home() / ".cache/kagglehub/datasets/wordsforthewise/lending-club"
if cached_dataset_path.exists():
    print("Using the cached LendingClub dataset...")
    dataset_path = cached_dataset_path
else:
    print("Downloading the LendingClub dataset from Kaggle...")
    dataset_path = kagglehub.dataset_download("wordsforthewise/lending-club")
csv_path = find_accepted_csv(dataset_path)
print("Data file:", csv_path)
df = load_clean_data(csv_path)

year = df["issue_d"].dt.year
train_mask = year <= 2015
val_mask = year == 2016
test_mask = year >= 2017
print("train/val/test:", train_mask.sum(), val_mask.sum(), test_mask.sum())
if min(train_mask.sum(), val_mask.sum(), test_mask.sum()) == 0:
    raise ValueError("One of the time-based datasets is empty.")

df_proc, X, cleaning_parameters = prepare_features(df, train_mask)
y = df["default"].to_numpy()
feature_names = X.columns.tolist()
chl_flag = (
    (df_proc["open_acc"] < 3)
    & ((df["emp_length"] == 0) | df["emp_length"].isna())
).to_numpy()

Xtr = X.loc[train_mask].to_numpy()
Xval = X.loc[val_mask].to_numpy()
Xte = X.loc[test_mask].to_numpy()
ytr, yval, yte = y[train_mask], y[val_mask], y[test_mask]
scaler = StandardScaler().fit(Xtr)
Xtr_s, Xval_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xval), scaler.transform(Xte)

# Recoveries is used for the profit calculation, not as a model feature.
charged_train = train_mask & (df["default"] == 1)
recovery_rates = (
    df.loc[charged_train, "recoveries"].fillna(0)
    / df.loc[charged_train, "loan_amnt"]
).replace([np.inf, -np.inf], np.nan).dropna().clip(0, 1)
recovery_rate = float(recovery_rates.mean())
print(f"Estimated training recovery rate: {recovery_rate:.4%}")

paid_train = train_mask & (df["default"] == 0)
contractual_interest = (
    df.loc[paid_train, "loan_amnt"]
    * (df.loc[paid_train, "int_rate"] / 100)
    * (df.loc[paid_train, "term"] / 12)
)
realised_interest_factors = (
    df.loc[paid_train, "total_rec_int"] / contractual_interest
).replace([np.inf, -np.inf], np.nan).dropna().clip(0, 2)
observed_interest_factor_median = float(realised_interest_factors.median())
observed_interest_factor_mean = float(realised_interest_factors.mean())
print(
    "Interest factor for fully paid training loans: "
    f"median={observed_interest_factor_median:.4f}, mean={observed_interest_factor_mean:.4f}; "
    f"EMV value used={INTEREST_FACTOR:.2f}"
)

gain_all = (
    df["loan_amnt"].to_numpy()
    * (df["int_rate"].to_numpy() / 100)
    * (df["term"].to_numpy() / 12)
    * INTEREST_FACTOR
)
loss_all = -df["loan_amnt"].to_numpy() * (1 - recovery_rate)
reject_cost_all = -gain_all
val_idx, test_idx = val_mask.to_numpy(), test_mask.to_numpy()
gain_val, loss_val, reject_val = gain_all[val_idx], loss_all[val_idx], reject_cost_all[val_idx]
gain_test, loss_test, reject_test = gain_all[test_idx], loss_all[test_idx], reject_cost_all[test_idx]


def lr_builder(parameters, _target):
    return LogisticRegression(
        class_weight="balanced", max_iter=1_000, random_state=RNG_SEED, **parameters
    )


def rf_builder(parameters, _target):
    return RandomForestClassifier(
        n_estimators=200, class_weight="balanced", max_features="sqrt",
        random_state=RNG_SEED, n_jobs=-1, **parameters,
    )


def xgb_builder(parameters, target):
    class_ratio = (target == 0).sum() / max((target == 1).sum(), 1)
    return xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=class_ratio,
        eval_metric="auc", early_stopping_rounds=30,
        random_state=RNG_SEED, n_jobs=-1, **parameters,
    )


model_specs = [
    ("LogisticRegression", lr_builder, {"C": [0.1, 1.0]}, Xtr_s, Xval_s, Xte_s),
    ("RandomForest", rf_builder, {"max_depth": [8, 12], "min_samples_leaf": [50]}, Xtr, Xval, Xte),
    ("XGBoost", xgb_builder, {"max_depth": [3, 5], "min_child_weight": [1]}, Xtr, Xval, Xte),
]

candidates = {}
for name, builder, grid, train_features, val_features, test_features in model_specs:
    best_params, cv_auc = tune_model(name, builder, grid, train_features, ytr)
    model = builder(best_params, ytr)
    fit_model(model, train_features, ytr)
    raw_val = model.predict_proba(val_features)[:, 1]
    raw_test = model.predict_proba(test_features)[:, 1]
    calibrator = make_prefit_calibrator(model)
    calibrator.fit(val_features, yval)
    cal_val = calibrator.predict_proba(val_features)[:, 1]
    cal_test = calibrator.predict_proba(test_features)[:, 1]
    threshold, validation_profit, profit_curve = scan_profit(
        yval, cal_val, gain_val, loss_val, reject_val
    )
    candidates[name] = {
        "model": model, "calibrator": calibrator, "params": best_params,
        "cv_auc": cv_auc, "raw_val": raw_val, "raw_test": raw_test,
        "cal_val": cal_val, "cal_test": cal_test, "threshold": threshold,
        "validation_profit": validation_profit, "profit_curve": profit_curve,
        "Xval": val_features, "Xtest": test_features,
    }
    print(f"{name}: best 2016 EMV threshold={threshold:.2f}, profit={validation_profit:,.0f}")

# Choose the model with the highest validation-period profit.
champion_name = max(candidates, key=lambda name: candidates[name]["validation_profit"])
champion = candidates[champion_name]
print(f"\nChampion selected by 2016 EMV: {champion_name}")

model_results = {}
for name, candidate in candidates.items():
    model_results[name] = {
        "best_parameters": candidate["params"],
        "mean_time_cv_auc": candidate["cv_auc"],
        "validation_auc_raw": float(roc_auc_score(yval, candidate["raw_val"])),
        "validation_brier_raw": float(brier_score_loss(yval, candidate["raw_val"])),
        "validation_brier_calibrated": float(brier_score_loss(yval, candidate["cal_val"])),
        "validation_optimal_threshold": candidate["threshold"],
        "validation_profit_optimised": candidate["validation_profit"],
        "test_roc_auc": float(roc_auc_score(yte, candidate["cal_test"])),
        "test_pr_auc": float(average_precision_score(yte, candidate["cal_test"])),
        "test_profit_at_0.5": portfolio_profit(
            yte, candidate["cal_test"], 0.50, gain_test, loss_test, reject_test
        ),
        "test_profit_at_validation_threshold": portfolio_profit(
            yte, candidate["cal_test"], candidate["threshold"], gain_test, loss_test, reject_test
        ),
    }

# Calibration curves.
plt.figure(figsize=(6.5, 5))
plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
for name, candidate in candidates.items():
    fraction, prediction = calibration_curve(yval, candidate["cal_val"], n_bins=10)
    plt.plot(prediction, fraction, marker="o", label=name)
plt.xlabel("Mean predicted default probability")
plt.ylabel("Observed default rate")
plt.legend(); plt.tight_layout()
plt.savefig(FIG_DIR / "fig_calibration_all_models.png", dpi=300); plt.close()

# ROC and precision-recall curves.
plt.figure(figsize=(6.5, 5))
for name, candidate in candidates.items():
    fpr, tpr, _ = roc_curve(yte, candidate["cal_test"])
    plt.plot(fpr, tpr, label=f"{name} ({model_results[name]['test_roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "fig_roc_all_models.png", dpi=300); plt.close()

plt.figure(figsize=(6.5, 5))
for name, candidate in candidates.items():
    precision, recall, _ = precision_recall_curve(yte, candidate["cal_test"])
    plt.plot(recall, precision, label=f"{name} ({model_results[name]['test_pr_auc']:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "fig_precision_recall.png", dpi=300); plt.close()

plt.figure(figsize=(6.5, 5))
for name, candidate in candidates.items():
    plt.plot(THRESHOLDS, candidate["profit_curve"] / 1e6, label=name)
plt.axvline(champion["threshold"], color="black", linestyle="--", label="Champion t*")
plt.xlabel("Approval threshold"); plt.ylabel("2016 simulated profit ($M)")
plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "fig_emv_threshold.png", dpi=300); plt.close()

# H2: SHAP subgroup comparison.
print("\nCalculating SHAP values...")
shap_rng = np.random.default_rng(RNG_SEED)
chl_full_test = chl_flag[test_idx]
if len(yte) > SHAP_SAMPLE_SIZE:
    # Keep every CHL case because this group is small.
    shap_indices = list(np.flatnonzero(chl_full_test))
    remaining = SHAP_SAMPLE_SIZE - len(shap_indices)
    chr_mask = ~chl_full_test
    for outcome in (0, 1):
        outcome_indices = np.flatnonzero(chr_mask & (yte == outcome))
        chr_outcome_count = (chr_mask & (yte == outcome)).sum()
        take = round(remaining * chr_outcome_count / chr_mask.sum())
        shap_indices.extend(shap_rng.choice(outcome_indices, take, replace=False))
    shap_indices = np.sort(np.asarray(shap_indices))
else:
    shap_indices = np.arange(len(yte))
Xte_shap = champion["Xtest"][shap_indices]
chl_test = chl_flag[test_idx][shap_indices]
if champion_name == "LogisticRegression":
    explainer = shap.LinearExplainer(champion["model"], Xtr_s)
else:
    explainer = shap.TreeExplainer(champion["model"])
shap_values = extract_shap_values(explainer, Xte_shap)
if not chl_test.any() or not (~chl_test).any():
    raise ValueError("The test data needs both CHL and CHR borrowers for H2.")

mean_chl = np.abs(shap_values[chl_test]).mean(axis=0)
mean_chr = np.abs(shap_values[~chl_test]).mean(axis=0)
rho, rho_p = spearmanr(mean_chl, mean_chr)
rng = np.random.default_rng(RNG_SEED)
chl_indices = np.flatnonzero(chl_test)
chr_indices = np.flatnonzero(~chl_test)
bootstrap_rhos = []
for _ in range(BOOTSTRAP_SAMPLES):
    sampled_chl = rng.choice(chl_indices, len(chl_indices), replace=True)
    sampled_chr = rng.choice(chr_indices, len(chr_indices), replace=True)
    bootstrap_rhos.append(spearmanr(
        np.abs(shap_values[sampled_chl]).mean(axis=0),
        np.abs(shap_values[sampled_chr]).mean(axis=0),
    ).statistic)
rho_ci_low, rho_ci_high = np.percentile(bootstrap_rhos, [2.5, 97.5])

shap.summary_plot(shap_values, Xte_shap, feature_names=feature_names, show=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_shap_global.png", dpi=300, bbox_inches="tight"); plt.close()
shap.summary_plot(shap_values[chl_test], Xte_shap[chl_test], feature_names=feature_names, show=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_shap_chl.png", dpi=300, bbox_inches="tight"); plt.close()
shap.summary_plot(shap_values[~chl_test], Xte_shap[~chl_test], feature_names=feature_names, show=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig_shap_chr.png", dpi=300, bbox_inches="tight"); plt.close()

chl_image = plt.imread(FIG_DIR / "fig_shap_chl.png")
chr_image = plt.imread(FIG_DIR / "fig_shap_chr.png")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(chl_image); axes[0].set_title("CHL borrowers"); axes[0].axis("off")
axes[1].imshow(chr_image); axes[1].set_title("CHR borrowers"); axes[1].axis("off")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_shap_chl_chr_side_by_side.png", dpi=300, bbox_inches="tight")
plt.close(fig)

order = np.argsort(-(mean_chl + mean_chr) / 2)[:10][::-1]
positions = np.arange(len(order))
plt.figure(figsize=(7, 5))
plt.barh(positions - 0.2, mean_chl[order], height=0.4, label="CHL")
plt.barh(positions + 0.2, mean_chr[order], height=0.4, label="CHR")
plt.yticks(positions, [feature_names[index] for index in order])
plt.xlabel("Mean |SHAP value|"); plt.legend(); plt.tight_layout()
plt.savefig(FIG_DIR / "fig_shap_subgroup_comparison.png", dpi=300); plt.close()

# H3 runs only when enough descriptions are available.
train_desc = df.loc[train_mask, "desc"].fillna("").astype(str)
nonempty_desc_fraction = float(train_desc.str.strip().ne("").mean())
nlp_result = {
    "training_nonempty_description_fraction": nonempty_desc_fraction,
    "minimum_required_fraction": NLP_MIN_NONEMPTY,
    "status": "infeasible_below_40_percent",
    "mean_time_cv_auc": None,
}
if nonempty_desc_fraction >= NLP_MIN_NONEMPTY:
    from nltk.sentiment import SentimentIntensityAnalyzer

    print("\nRunning the H3 NLP comparison...")
    sentiment = SentimentIntensityAnalyzer()
    vader = df["desc"].astype(str).apply(sentiment.polarity_scores).apply(pd.Series).astype("float32")
    tfidf = TfidfVectorizer(max_features=50, stop_words="english")
    tfidf_train = tfidf.fit_transform(train_desc)
    dense_train = sparse.csr_matrix(np.hstack([Xtr, vader.loc[train_mask].to_numpy()]))
    if champion_name == "LogisticRegression":
        dense_train = sparse.csr_matrix(
            np.hstack([Xtr_s, vader.loc[train_mask].to_numpy()])
        )
    nlp_train = sparse.hstack([dense_train, tfidf_train], format="csr")
    nlp_scores = []
    for fit_idx, score_idx in TimeSeriesSplit(n_splits=CV_SPLITS).split(nlp_train):
        if champion_name == "LogisticRegression":
            nlp_model = lr_builder(champion["params"], ytr[fit_idx])
        elif champion_name == "RandomForest":
            nlp_model = rf_builder(champion["params"], ytr[fit_idx])
        else:
            nlp_model = xgb_builder(champion["params"], ytr[fit_idx])
        fit_model(nlp_model, nlp_train[fit_idx], ytr[fit_idx])
        nlp_scores.append(roc_auc_score(
            ytr[score_idx], nlp_model.predict_proba(nlp_train[score_idx])[:, 1]
        ))
    nlp_result = {
        "training_nonempty_description_fraction": nonempty_desc_fraction,
        "minimum_required_fraction": NLP_MIN_NONEMPTY,
        "status": "completed",
        "mean_time_cv_auc": float(np.mean(nlp_scores)),
        "tabular_champion_mean_time_cv_auc": champion["cv_auc"],
        "auc_difference": float(np.mean(nlp_scores) - champion["cv_auc"]),
    }

results = {
    "full_run": not FAST_MODE,
    "sampling_design": {
        "method": "issue-month and outcome stratified random sampling",
        "target_limits": FAST_LIMITS if FAST_MODE else FULL_LIMITS,
        "shap_sample_size": int(len(shap_indices)),
    },
    "data_source": str(csv_path),
    "n_total": int(len(df)), "n_train": int(train_mask.sum()),
    "n_validation": int(val_mask.sum()), "n_test": int(test_mask.sum()),
    "default_rate": float(df["default"].mean()),
    "recovery_rate_estimated_from_training": recovery_rate,
    "interest_factor": INTEREST_FACTOR,
    "observed_interest_factor_training_fully_paid_median": observed_interest_factor_median,
    "observed_interest_factor_training_fully_paid_mean": observed_interest_factor_mean,
    "model_feature_columns": feature_names,
    "post_origination_fields_used_as_model_features": [],
    "post_origination_fields_used_only_for_emv_validation": [
        "recoveries", "total_rec_int",
    ],
    "data_cleaning_rules": [
        "Keep only resolved Fully Paid and Charged Off outcomes",
        "Drop rows missing issue date, loan amount, term, or interest rate",
        "Require annual income above zero and DTI between 0 and 100",
        "Impute numeric missing values with training-period medians",
        "Clip model numeric features to training-period 0.1% and 99.9% quantiles",
        "Fit categorical levels and StandardScaler on training data only",
    ],
    "champion_selected_by_validation_emv": champion_name,
    "champion_validation_threshold": champion["threshold"],
    "champion_test_profit_gain_vs_0.5": (
        model_results[champion_name]["test_profit_at_validation_threshold"]
        - model_results[champion_name]["test_profit_at_0.5"]
    ),
    "models": model_results,
    "h2": {
        "n_chl_shap_sample": int(chl_test.sum()),
        "n_chr_shap_sample": int((~chl_test).sum()),
        "spearman_rho": float(rho), "spearman_p": float(rho_p),
        "rho_bootstrap_95_ci": [float(rho_ci_low), float(rho_ci_high)],
        "structural_difference_rho_below_0.70": bool(rho < 0.70),
    },
    "h3": nlp_result,
    "cleaning_parameters_from_training": cleaning_parameters,
}
with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2, ensure_ascii=False)
pd.DataFrame(model_results).T.to_csv(OUTPUT_DIR / "model_comparison.csv")
pd.DataFrame({
    "feature": feature_names,
    "coefficient": candidates["LogisticRegression"]["model"].coef_[0],
}).sort_values("coefficient", key=np.abs, ascending=False).to_csv(
    OUTPUT_DIR / "logistic_regression_coefficients.csv", index=False
)
df.groupby([df["issue_d"].dt.year, "default"]).size().unstack(fill_value=0).to_csv(
    OUTPUT_DIR / "cleaning_summary_by_year.csv"
)
print("\n=== Test run complete ===" if FAST_MODE else "\n=== Analysis complete ===")
print(json.dumps(results, indent=2, ensure_ascii=False))
print("Output folder:", OUTPUT_DIR)
