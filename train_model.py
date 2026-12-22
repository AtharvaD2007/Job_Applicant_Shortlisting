"""
Job Applicant Shortlisting Classifier with Fairness Check
Training script (Case Study No. 144, Module V - Supervised Learning: Classification)

Run from the project folder:
    python train_model.py

What this script does, step by step:
    1.  Generates a synthetic dataset of 800 applicants (seed 42) -> dataset/applicants.csv
    2.  Loads, checks and cleans the dataset (duplicates removed; missing values imputed in the pipeline)
    3.  Saves exploratory data analysis (EDA) graphs -> report/figures/
    4.  Builds a Pipeline: imputation (median / most frequent) + StandardScaler + OneHotEncoder
        + LogisticRegression
    5.  Splits the data 80:20 (stratified) and trains on the training part only
    6.  Evaluates accuracy, precision, recall, F1 and the confusion matrix on the test set
    7.  Runs the fairness audit (group-wise selection rates and gaps) on the test set
    8.  Saves the trained pipeline -> models/shortlist_model.pkl
    9.  Creates the one-page PDF report -> report/fairness_report.pdf

The 'group' column is used ONLY for the fairness audit. It is never a model feature.
"""

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")   # draw graphs to files (no pop-up windows)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

# ------------------------------------------------------------------
# Settings and file paths (relative to this file's folder)
# ------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset" / "applicants.csv"
MODEL_PATH = PROJECT_DIR / "models" / "shortlist_model.pkl"
REPORT_PATH = PROJECT_DIR / "report" / "fairness_report.pdf"
FIGURES_DIR = PROJECT_DIR / "report" / "figures"

RANDOM_SEED = 42          # one seed everywhere -> reproducible results
N_APPLICANTS = 800
TEST_SIZE = 0.20

NUMERIC_FEATURES = ["experience", "test_score"]
CATEGORICAL_FEATURES = ["skill_match", "education"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # note: no 'group' here
TARGET = "shortlisted"

SKILL_ORDER = ["Low", "Medium", "High"]
EDU_ORDER = ["Diploma", "Bachelor's", "Master's", "PhD"]

sns.set_theme(style="whitegrid", palette="pastel")


def heading(text):
    # Prints a clear section title in the terminal output
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=110)
    plt.close(fig)
    print(f"  graph saved: report/figures/{name}")


# ------------------------------------------------------------------
# 1. Synthetic dataset generation
# ------------------------------------------------------------------
def generate_dataset():
    """Creates realistic, noisy applicant data.

    - Shortlisting probability rises with experience, test score, skill match and education.
    - The label is a random draw from that probability, so the data is NOT perfectly predictable.
    - Group B has a slightly lower share of Master's/PhD degrees, and the historical decisions
      contain a small penalty for Group B (simulated historical bias for the audit to detect).
    - A few missing values and duplicate rows are added so that data cleaning has a purpose.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # Demographic group (used ONLY for the fairness audit)
    group = rng.choice(["Group A", "Group B"], size=N_APPLICANTS, p=[0.55, 0.45])

    # Experience: right-skewed, 1 decimal, limited to 0-15 years
    experience = np.round(np.clip(rng.gamma(shape=2.2, scale=2.3, size=N_APPLICANTS), 0, 15), 1)

    # Test score: roughly normal around 62, limited to 0-100
    test_score = np.clip(rng.normal(loc=62, scale=15, size=N_APPLICANTS), 0, 100).round(0)

    # Skill match: Low / Medium / High
    skill_match = rng.choice(SKILL_ORDER, size=N_APPLICANTS, p=[0.30, 0.45, 0.25])

    # Education: slightly different distribution for the two groups
    edu_for_a = rng.choice(EDU_ORDER, size=N_APPLICANTS, p=[0.15, 0.50, 0.28, 0.07])
    edu_for_b = rng.choice(EDU_ORDER, size=N_APPLICANTS, p=[0.22, 0.52, 0.21, 0.05])
    education = np.where(group == "Group A", edu_for_a, edu_for_b)

    # Historical shortlisting decision
    skill_points = pd.Series(skill_match).map({"Low": -1.0, "Medium": 0.0, "High": 1.1}).to_numpy()
    edu_points = pd.Series(education).map({"Diploma": -0.6, "Bachelor's": 0.0,
                                           "Master's": 0.5, "PhD": 0.8}).to_numpy()
    historical_bias = np.where(group == "Group B", -0.45, 0.0)   # simulated past bias

    log_odds = (-0.6
                + 0.22 * (experience - 5)
                + 0.065 * (test_score - 62)
                + skill_points + edu_points + historical_bias)
    probability = 1 / (1 + np.exp(-log_odds))          # sigmoid
    shortlisted = rng.binomial(n=1, p=probability)     # random outcome -> realistic noise

    raw_df = pd.DataFrame({
        "experience": experience,
        "test_score": test_score,
        "skill_match": skill_match,
        "education": education,
        "group": group,
        "shortlisted": shortlisted,
    })

    # A few realistic data-quality problems
    missing_score_rows = rng.choice(N_APPLICANTS, size=6, replace=False)
    missing_edu_rows = rng.choice(N_APPLICANTS, size=5, replace=False)
    raw_df.loc[missing_score_rows, "test_score"] = np.nan
    raw_df.loc[missing_edu_rows, "education"] = np.nan

    duplicate_rows = raw_df.sample(n=8, random_state=RANDOM_SEED)   # double submissions
    raw_df = pd.concat([raw_df, duplicate_rows], ignore_index=True)
    return raw_df


# ------------------------------------------------------------------
# 2. Loading, checking and cleaning
# ------------------------------------------------------------------
def clean_data(df):
    """Same rules as in app.py.

    - Exact duplicate rows (double submissions) are removed.
    - Rows are kept even if a FEATURE is missing: missing values are filled in later by the
      SimpleImputer inside the pipeline (median for numbers, most frequent value for categories).
      The imputer learns these values from the TRAINING data only, so there is no data leakage.
    - Only rows without a target or group (which cannot be imputed) would be dropped.
    """
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET, "group"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    print("Raw shape:", df.shape)
    print("\nMissing values per column:\n" + df.isnull().sum().to_string())
    n_duplicates = int(df.duplicated().sum())
    n_missing_rows = int(df.isnull().any(axis=1).sum())
    print(f"\nExact duplicate rows: {n_duplicates} | rows with a missing value: {n_missing_rows}")

    rows_before = len(df)
    df = clean_data(df)
    print(f"Rows before cleaning: {rows_before} | after removing duplicates: {len(df)}")
    print("Missing values kept for imputation in the pipeline:",
          df[FEATURES].isnull().sum()[lambda s: s > 0].to_dict())

    # Sanity checks on ranges and categories (ignoring the missing values)
    assert df["experience"].dropna().between(0, 15).all()
    assert df["test_score"].dropna().between(0, 100).all()
    assert set(df["skill_match"].dropna()) <= set(SKILL_ORDER)
    assert set(df["education"].dropna()) <= set(EDU_ORDER)
    assert set(df["group"]) <= {"Group A", "Group B"}
    assert set(df[TARGET]) <= {0, 1}
    print("All range and category checks passed.")

    print("\nSummary statistics:\n" + df.describe().round(2).to_string())
    for col in ["skill_match", "education", "group", TARGET]:
        print(f"\n{col} counts:\n" + df[col].value_counts().to_string())
    return df, n_duplicates, n_missing_rows


# ------------------------------------------------------------------
# 3. Exploratory data analysis (graphs saved to report/figures/)
# ------------------------------------------------------------------
def run_eda(df):
    print(f"Overall shortlist rate: {df[TARGET].mean() * 100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=df, x=TARGET, ax=axes[0])
    axes[0].set_title("Target balance (0 = not shortlisted, 1 = shortlisted)")
    sns.countplot(data=df, x="group", ax=axes[1])
    axes[1].set_title("Applicants per demographic group")
    save_figure(fig, "01_target_and_groups.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="experience", hue=TARGET, bins=20, multiple="stack", ax=axes[0])
    axes[0].set_title("Experience vs shortlisting")
    sns.histplot(data=df, x="test_score", hue=TARGET, bins=20, multiple="stack", ax=axes[1])
    axes[1].set_title("Test score vs shortlisting")
    save_figure(fig, "02_numeric_features.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    (df.groupby("skill_match")[TARGET].mean().reindex(SKILL_ORDER) * 100).plot(
        kind="bar", ax=axes[0], color="#a8d5ba", rot=0)
    axes[0].set_title("Shortlist rate (%) by skill match")
    (df.groupby("education")[TARGET].mean().reindex(EDU_ORDER) * 100).plot(
        kind="bar", ax=axes[1], color="#b5c7f0", rot=0)
    axes[1].set_title("Shortlist rate (%) by education")
    save_figure(fig, "03_categorical_features.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(df[["experience", "test_score", TARGET]].corr(), annot=True, fmt=".2f",
                cmap="PuBu", ax=axes[0])
    axes[0].set_title("Correlation of numerical columns")
    pd.crosstab(df["group"], df["education"], normalize="index")[EDU_ORDER].mul(100).plot(
        kind="bar", stacked=True, ax=axes[1], rot=0, colormap="Pastel1")
    axes[1].set_title("Education mix (%) within each group")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, "04_correlation_and_education_mix.png")


# ------------------------------------------------------------------
# 4. Pipeline: encoding + standardization + Logistic Regression
# ------------------------------------------------------------------
def build_pipeline():
    """Preprocessing + model in one pipeline.

    Numerical features (experience, test_score):
        1. SimpleImputer(strategy="median") fills missing numbers with the training median
           (median is robust to skewed data and outliers, e.g. right-skewed experience).
        2. StandardScaler gives mean 0 and std 1 (z = (x - mean) / std).
    Categorical features (skill_match, education):
        1. SimpleImputer(strategy="most_frequent") fills missing categories with the mode.
        2. OneHotEncoder turns each category into its own 0/1 column.
    Everything is inside the pipeline, so it learns ONLY from the training data (no leakage).
    """
    numeric_steps = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_steps, NUMERIC_FEATURES),
        ("cat", categorical_steps, CATEGORICAL_FEATURES),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])


# ------------------------------------------------------------------
# 5. Fairness helpers
# ------------------------------------------------------------------
def selection_rates(data, outcome_col):
    # Percentage of applicants with outcome = 1 in each group
    return data.groupby("group")[outcome_col].mean().mul(100).round(2)


def selection_gap(rates):
    # Highest group rate minus lowest group rate, in percentage points
    return round(rates.max() - rates.min(), 2)


# ------------------------------------------------------------------
# 6. One-page PDF report
# ------------------------------------------------------------------
def add_block(fig, y, title, body, width=108, size=9.1, line_h=0.0152):
    # Writes a heading and a wrapped paragraph; returns the next free y position
    fig.text(0.06, y, title, fontsize=11.5, weight="bold", color="#3b4a6b")
    y -= 0.021
    for line in textwrap.wrap(body, width=width):
        fig.text(0.06, y, line, fontsize=size, color="#333333")
        y -= line_h
    return y - 0.011


def create_report(r):
    """Builds report/fairness_report.pdf from the results dictionary r (no hard-coded numbers)."""
    hist, pred = r["historical_rates"], r["predicted_rates"]
    fig = plt.figure(figsize=(8.27, 11.69))   # A4 portrait

    # Title band
    fig.patches.append(plt.Rectangle((0, 0.935), 1, 0.065, transform=fig.transFigure, color="#dfe7f7"))
    fig.text(0.06, 0.968, "Job Applicant Shortlisting Classifier with Fairness Check",
             fontsize=15, weight="bold", color="#2d3a5a")
    fig.text(0.06, 0.946, "Case Study No. 144  |  Module V - Supervised Learning: Classification (CO3)  |  "
             "One-page project report", fontsize=8.5, color="#555555")

    y = 0.912
    y = add_block(fig, y, "1. Introduction",
        "An HR department needs a tool that estimates how likely a job applicant is to be shortlisted from "
        "work experience, test score, skill match and education, together with a fairness audit that compares "
        "selection rates between two demographic groups (Group A and Group B).")
    y = add_block(fig, y, "2. Dataset",
        f"Synthetic data for {N_APPLICANTS} applicants was generated with NumPy (seed {RANDOM_SEED}) and saved as "
        f"dataset/applicants.csv ({r['raw_rows']} raw rows incl. {r['n_duplicates']} exact duplicates and "
        f"{r['n_missing_rows']} rows with missing values). After removing duplicates, {r['clean_rows']} applicants remain "
        f"(Group A: {r['group_counts'].get('Group A', 0)}, Group B: {r['group_counts'].get('Group B', 0)}; overall "
        f"shortlist rate {r['overall_rate']:.1f}%). Shortlisting was simulated as a random outcome whose "
        "probability rises with qualifications, plus a small simulated historical penalty for Group B, so the data "
        "is noisy and contains bias for the audit to detect.")
    y = add_block(fig, y, "3. Methodology",
        "Scikit-Learn Pipeline: ColumnTransformer with median imputation + StandardScaler (experience, test_score) "
        "and most-frequent imputation + OneHotEncoder (skill_match, education), followed by LogisticRegression. "
        "Missing values are imputed with statistics learned from the training data only. Stratified 80:20 split "
        f"(random_state={RANDOM_SEED}); preprocessing is fitted on training data only, and all metrics use the "
        "unseen test set. The group column is excluded from the model features and kept only for auditing. "
        "The fitted pipeline is saved with Joblib.")
    y = add_block(fig, y, "4. Why Logistic Regression?",
        "It is built for binary outcomes, outputs a probability, trains fast on small data and is interpretable: "
        "each coefficient shows how a feature raises or lowers the shortlist odds, which supports transparent, "
        "auditable hiring decisions.")

    # Results table
    fig.text(0.06, y, f"5. Results (held-out test set, n = {r['test_rows']})",
             fontsize=11.5, weight="bold", color="#3b4a6b")
    y -= 0.014
    rows = [
        ["Accuracy", f"{r['accuracy']*100:.2f}%", "Group A historical rate", f"{hist['Group A']:.2f}%"],
        ["Precision", f"{r['precision']:.3f}", "Group B historical rate", f"{hist['Group B']:.2f}%"],
        ["Recall", f"{r['recall']:.3f}", "Group A predicted rate", f"{pred['Group A']:.2f}%"],
        ["F1-score", f"{r['f1']:.3f}", "Group B predicted rate", f"{pred['Group B']:.2f}%"],
        ["Baseline accuracy", f"{r['baseline_accuracy']*100:.2f}%", "Historical gap", f"{r['historical_gap']:.2f} pp"],
        ["Test applicants A / B", f"{r['test_group_counts']['Group A']} / {r['test_group_counts']['Group B']}",
         "Predicted gap", f"{r['predicted_gap']:.2f} pp"],
    ]
    table_ax = fig.add_axes([0.06, y - 0.165, 0.50, 0.16])
    table_ax.axis("off")
    tbl = table_ax.table(cellText=rows, colLabels=["Metric", "Value", "Fairness measure", "Value"],
                         loc="upper left", cellLoc="left", colWidths=[0.30, 0.17, 0.38, 0.17])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1, 1.55)
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d0d7e6")
        if row == 0:
            cell.set_facecolor("#dfe7f7")
            cell.set_text_props(weight="bold")

    # Fairness chart
    summary = r["fairness_summary"]
    chart_ax = fig.add_axes([0.63, y - 0.165, 0.32, 0.15])
    x = np.arange(len(summary.index))
    b1 = chart_ax.bar(x - 0.18, summary.iloc[:, 0], 0.36, label="Historical", color="#b5c7f0")
    b2 = chart_ax.bar(x + 0.18, summary.iloc[:, 1], 0.36, label="Predicted", color="#f6c6a8")
    chart_ax.bar_label(b1, fmt="%.1f", fontsize=6.5)
    chart_ax.bar_label(b2, fmt="%.1f", fontsize=6.5)
    chart_ax.set_xticks(x, summary.index, fontsize=7.5)
    chart_ax.set_ylim(0, summary.values.max() * 1.3)
    chart_ax.set_ylabel("Selection rate (%)", fontsize=7)
    chart_ax.tick_params(axis="y", labelsize=6.5)
    chart_ax.set_title("6. Fairness chart: selection rate by group", fontsize=8, weight="bold", color="#3b4a6b")
    chart_ax.legend(fontsize=6.5, frameon=False)
    chart_ax.spines[["top", "right"]].set_visible(False)
    y -= 0.205

    y = add_block(fig, y, "7. Conclusion",
        f"The model reaches {r['accuracy']*100:.1f}% accuracy (baseline {r['baseline_accuracy']*100:.1f}%), with "
        f"precision {r['precision']:.2f} and recall {r['recall']:.2f}, so it is useful as a screening aid but still "
        f"makes errors. Historically, {hist.idxmax()} had the higher selection rate on the test set (gap "
        f"{r['historical_gap']:.2f} pp); the model's predicted gap is {r['predicted_gap']:.2f} pp with "
        f"{pred.idxmax()} higher. Although the model never sees the group label, differences can still "
        "arise through qualifications that differ between groups and through biased historical labels. A selection "
        "rate gap signals a potential fairness concern requiring investigation; it does not automatically prove "
        "discrimination, and a small gap does not prove the model is fair. The test set is small, so rates carry "
        "sampling uncertainty.")
    add_block(fig, y, "8. Ethical Considerations and Human Oversight",
        "This tool is intended only for preliminary applicant screening and educational demonstration. Predictions "
        "may contain errors or biases and must not be treated as final hiring decisions. Every final hiring decision "
        "must be made by a qualified human recruiter after reviewing the applicant's complete profile. The model must "
        "never be used as the sole basis for selecting or rejecting an applicant. The audit should be repeated "
        "whenever the data or model changes, and other fairness measures (e.g. error rates per group) should also "
        "be reviewed.")

    fig.text(0.06, 0.02, f"Generated by train_model.py using scikit-learn {sklearn.__version__}. "
             "All figures are computed from the trained model; none are hard-coded.", fontsize=7, color="#888888")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_PATH, format="pdf")
    plt.close(fig)


# ------------------------------------------------------------------
# Main program
# ------------------------------------------------------------------
def main():
    print("Project folder:", PROJECT_DIR)
    print(f"pandas {pd.__version__} | numpy {np.__version__} | scikit-learn {sklearn.__version__}")

    heading("1. Generating the synthetic dataset")
    raw_df = generate_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(raw_df)} rows to dataset/applicants.csv")

    heading("2. Loading, checking and cleaning the dataset")
    df, n_duplicates, n_missing_rows = load_and_clean()

    heading("3. Exploratory data analysis")
    run_eda(df)

    heading("4. Features, target and train-test split (80:20, stratified)")
    X = df[FEATURES]        # model inputs (no group column)
    y = df[TARGET]          # what we predict
    groups = df["group"]    # kept separately, used only for the fairness audit
    assert "group" not in X.columns

    # groups is split together with X and y so we know each test applicant's group
    X_train, X_test, y_train, y_test, group_train, group_test = train_test_split(
        X, y, groups, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
    print("Model features:", FEATURES)
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Shortlist rate - train: {y_train.mean()*100:.1f}% | test: {y_test.mean()*100:.1f}%")

    heading("5. Training the Logistic Regression pipeline (training data only)")
    model = build_pipeline()
    model.fit(X_train, y_train)
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.named_steps["classifier"].coef_[0].round(3),
    }).sort_values("coefficient", ascending=False)
    pre = model.named_steps["preprocessor"]
    num_imputer = pre.named_transformers_["num"].named_steps["impute"]
    cat_imputer = pre.named_transformers_["cat"].named_steps["impute"]
    print("Imputation values learned from training data:",
          {**dict(zip(NUMERIC_FEATURES, num_imputer.statistics_)),
           **dict(zip(CATEGORICAL_FEATURES, cat_imputer.statistics_))})
    print("Intercept:", round(model.named_steps["classifier"].intercept_[0], 3))
    print(coefficients.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=coefficients, x="coefficient", y="feature", ax=ax,
                hue=coefficients["coefficient"] > 0, palette={True: "#a8d5ba", False: "#f4b6b6"}, legend=False)
    ax.set_title("Logistic Regression coefficients (positive = raises shortlist chance)")
    save_figure(fig, "05_coefficients.png")

    heading("6. Evaluation on the unseen test set")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    baseline_accuracy = (y_test == 0).mean()      # always predicting "not shortlisted"
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"Accuracy : {accuracy*100:.2f}%  (baseline always 'no': {baseline_accuracy*100:.2f}%)")
    print(f"Precision: {precision:.3f}\nRecall   : {recall:.3f}\nF1-score : {f1:.3f}\n")
    print(classification_report(y_test, y_pred, target_names=["Not shortlisted", "Shortlisted"]))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Not shortlisted", "Shortlisted"]).plot(
        ax=ax, cmap="PuBu", colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    ax.grid(False)
    save_figure(fig, "06_confusion_matrix.png")

    heading("7. Fairness audit (held-out test set)")
    audit_df = pd.DataFrame({
        "group": group_test.values,
        "historical": y_test.values,   # real past decision
        "predicted": y_pred,           # model decision
    })
    historical_rates = selection_rates(audit_df, "historical")
    predicted_rates = selection_rates(audit_df, "predicted")
    historical_gap = selection_gap(historical_rates)
    predicted_gap = selection_gap(predicted_rates)
    fairness_summary = pd.DataFrame({
        "Historical selection rate (%)": historical_rates,
        "Predicted selection rate (%)": predicted_rates,
    })
    print("Test applicants per group:", audit_df["group"].value_counts().sort_index().to_dict())
    print(fairness_summary.to_string())
    print(f"\nHistorical selection rate gap: {historical_gap:.2f} percentage points")
    print(f"Predicted selection rate gap : {predicted_gap:.2f} percentage points")
    print(f"Disparate impact ratio (lowest/highest) - historical: "
          f"{historical_rates.min()/historical_rates.max():.2f}, predicted: "
          f"{predicted_rates.min()/predicted_rates.max():.2f}  (below 0.80 is commonly flagged)")

    per_group = audit_df.groupby("group").apply(
        lambda d: pd.Series({
            "test applicants": len(d),
            "accuracy (%)": round(accuracy_score(d["historical"], d["predicted"]) * 100, 2),
            "recall (%)": round(recall_score(d["historical"], d["predicted"], zero_division=0) * 100, 2),
        }), include_groups=False)
    print("\nPer-group error rates:\n" + per_group.to_string())
    print("\nNote: a selection rate gap is a potential fairness concern that requires investigation; it does not "
          "automatically prove discrimination. A small gap does not prove the model is fair either.")

    fig, ax = plt.subplots(figsize=(7, 4))
    fairness_summary.plot(kind="bar", ax=ax, rot=0, color=["#b5c7f0", "#f6c6a8"], edgecolor="white")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=9)
    ax.set_ylabel("Selection rate (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, fairness_summary.values.max() * 1.25)
    ax.set_title(f"Selection rates on test set | historical gap {historical_gap:.1f} pp, "
                 f"predicted gap {predicted_gap:.1f} pp", fontsize=10)
    save_figure(fig, "07_fairness_comparison.png")

    heading("8. Saving the trained pipeline")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    assert (reloaded.predict(X_test) == y_pred).all()   # saved file gives identical predictions
    print("Model saved to models/shortlist_model.pkl and verified after reloading.")

    heading("9. Creating the one-page PDF report")
    results = {
        "raw_rows": len(raw_df), "clean_rows": len(df),
        "n_duplicates": n_duplicates, "n_missing_rows": n_missing_rows,
        "group_counts": df["group"].value_counts(), "overall_rate": df[TARGET].mean() * 100,
        "test_rows": len(audit_df), "test_group_counts": audit_df["group"].value_counts(),
        "accuracy": accuracy, "baseline_accuracy": baseline_accuracy,
        "precision": precision, "recall": recall, "f1": f1,
        "historical_rates": historical_rates, "predicted_rates": predicted_rates,
        "historical_gap": historical_gap, "predicted_gap": predicted_gap,
        "fairness_summary": fairness_summary,
    }
    create_report(results)
    print("Report saved to report/fairness_report.pdf")

    heading("Final observations")
    print(f"1. Test accuracy {accuracy*100:.2f}% (baseline {baseline_accuracy*100:.2f}%), precision {precision:.3f}, "
          f"recall {recall:.3f}, F1 {f1:.3f}.")
    print(f"2. Strongest positive factor: '{coefficients.iloc[0]['feature']}' "
          f"(coefficient {coefficients.iloc[0]['coefficient']:.2f}).")
    print(f"3. Historical gap {historical_gap:.2f} pp ({historical_rates.idxmax()} higher); "
          f"predicted gap {predicted_gap:.2f} pp ({predicted_rates.idxmax()} higher).")
    print("4. The model never sees 'group', but group differences can still arise through features that differ "
          "between groups and through biased historical labels.")
    print(f"5. With only {len(audit_df)} test applicants, the rates carry considerable sampling uncertainty.")
    print("6. Final hiring decisions must always be made by a qualified human recruiter.")


if __name__ == "__main__":
    main()
