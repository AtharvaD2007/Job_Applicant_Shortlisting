from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# Paths and settings (must match train_model.py)
# ------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset" / "applicants.csv"
MODEL_PATH = PROJECT_DIR / "models" / "shortlist_model.pkl"

RANDOM_SEED = 42
TEST_SIZE = 0.20
NUMERIC_FEATURES = ["experience", "test_score"]
CATEGORICAL_FEATURES = ["skill_match", "education"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "shortlisted"

SKILL_OPTIONS = ["Low", "Medium", "High"]
EDUCATION_OPTIONS = ["Diploma", "Bachelor's", "Master's", "PhD"]

# Readable names for the original features
FEATURE_LABELS = {
    "experience": "Work experience",
    "test_score": "Test score",
    "skill_match": "Skill match",
    "education": "Education level",
}

# Soft pastel colours used by every chart
BLUE, PEACH, GREEN, PINK, LILAC = "#9fb7e8", "#f6c6a8", "#a8d5ba", "#f4b6b6", "#c9b8e8"
INK = "#2f3a52"


# ------------------------------------------------------------------
# Page setup and soft pastel styling
# ------------------------------------------------------------------
st.set_page_config(page_title="Applicant Shortlisting & Fairness Audit",
                   page_icon="🧾", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #f7f8fc; }
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1180px; }
    h1, h2, h3, h4 { color: #34405e; letter-spacing: -0.01em; }

    /* Header */
    .hero {
        background: linear-gradient(120deg, #dfe7f7 0%, #efe4f6 55%, #fdeee4 100%);
        border-radius: 18px; padding: 1.5rem 1.9rem; margin-bottom: 1rem;
        border: 1px solid #e3e6f2;
    }
    .hero h1 { margin: 0; font-size: 1.85rem; }
    .hero p { margin: .3rem 0 .9rem 0; color: #5a6680; }
    .chip {
        display: inline-block; background: rgba(255,255,255,.75); border: 1px solid #dfe3ef;
        border-radius: 999px; padding: .22rem .75rem; margin: 0 .4rem .3rem 0;
        font-size: .82rem; color: #46526e;
    }
    .chip b { color: #2f3a52; }


    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid #e3e6f2; }
    .stTabs [data-baseweb="tab"] {
        background: #eef1f8; border-radius: 10px 10px 0 0; padding: .55rem 1.1rem;
    }
    .stTabs [aria-selected="true"] { background: #ffffff; }
    .stTabs [data-baseweb="tab"] p { font-size: .98rem; font-weight: 600; }

    /* Cards */
    .card {
        background: #ffffff; border: 1px solid #e6e9f2; border-radius: 16px;
        padding: 1.15rem 1.35rem; box-shadow: 0 2px 8px rgba(60, 70, 110, .05);
    }
    .result-yes { background: linear-gradient(135deg, #eaf7ef, #ffffff); border-color: #bfe3cc; }
    .result-no  { background: linear-gradient(135deg, #fcecec, #ffffff); border-color: #f0c9c9; }
    .result-title { font-size: 1.3rem; font-weight: 700; color: #34405e; }
    .result-prob { font-size: 2.8rem; font-weight: 800; color: #34405e; line-height: 1.1; margin: .2rem 0; }
    .muted { color: #6b7590; font-size: .88rem; }
    .badge {
        display: inline-block; border-radius: 8px; padding: .15rem .55rem; font-size: .78rem;
        font-weight: 600; margin-top: .4rem;
    }
    .badge-warn { background: #fff1d6; color: #8a6420; }
    .badge-ok { background: #e3f3e9; color: #2f6b46; }
    .badge-no { background: #fbe3e3; color: #8a3b3b; }

    /* Probability bar with a 50% threshold marker */
    .pbar { position: relative; height: 14px; background: #eceff6; border-radius: 999px; margin: .7rem 0 .25rem 0; }
    .pfill { height: 14px; border-radius: 999px; }
    .pmark { position: absolute; left: 50%; top: -4px; width: 2px; height: 22px; background: #7b86a3; }
    .pscale { display: flex; justify-content: space-between; font-size: .72rem; color: #8a93ab; }

    /* Input summary list */
    .summary-row { display: flex; justify-content: space-between; padding: .5rem 0; border-bottom: 1px dashed #e6e9f2; }
    .summary-row:last-child { border-bottom: none; }
    .summary-row span { color: #6b7590; }
    .summary-row b { color: #2f3a52; }

    .section-label {
        text-transform: uppercase; font-size: .74rem; letter-spacing: .08em; color: #8a93ab;
        font-weight: 700; margin: 1.2rem 0 .1rem 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e6e9f2; border-radius: 14px; padding: .75rem 1rem;
        box-shadow: 0 2px 6px rgba(60, 70, 110, .04);
    }
    div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Making sure the model exists, then loading it (cached)
# ------------------------------------------------------------------
def ensure_model_and_data():
    """Lets the app work on its own.

    If the dataset or model file is missing (or the model cannot be loaded, e.g. after a
    scikit-learn upgrade), the app runs train_model.py once to create them. In normal use the
    files already exist and the saved model is simply loaded - the app does not retrain it.
    """
    needs_training = not MODEL_PATH.exists() or not DATA_PATH.exists()
    if not needs_training:
        try:
            joblib.load(MODEL_PATH)
        except Exception:
            needs_training = True
    if needs_training:
        import train_model
        with st.spinner("Model not found - creating the dataset and training the model (one-time step)..."):
            train_model.main()
        st.cache_resource.clear()
        st.cache_data.clear()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def clean_data(df):
    # Same cleaning rules as train_model.py: remove duplicates only.
    # Missing feature values are filled in by the imputers inside the saved pipeline.
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET, "group"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


@st.cache_data
def load_data_and_split():
    # Rebuilds exactly the same held-out test set as train_model.py
    df = clean_data(pd.read_csv(DATA_PATH))
    X, y, groups = df[FEATURES], df[TARGET], df["group"]
    X_train, X_test, y_train, y_test, _, group_test = train_test_split(
        X, y, groups, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
    return df, len(X_train), X_test, y_test, group_test


def selection_rates(data, outcome_col):
    # Percentage of applicants with outcome = 1 in each group
    return data.groupby("group")[outcome_col].mean().mul(100).round(2)


def selection_gap(rates):
    # Highest minus lowest group rate, in percentage points
    return round(rates.max() - rates.min(), 2)


def make_applicant(experience, test_score, skill_match, education):
    return pd.DataFrame([{
        "experience": float(experience),
        "test_score": float(test_score),
        "skill_match": skill_match,
        "education": education,
    }])


def explain_prediction(model, applicant):
    """Splits the model's log-odds into one contribution per original feature.

    Logistic Regression computes: log-odds = intercept + sum(coefficient x transformed value).
    We take the actual fitted coefficients and the actual transformed input, multiply them,
    and add the pieces of the same original feature together (e.g. all education columns).
    """
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = np.asarray(preprocessor.transform(applicant))[0]
    names = preprocessor.get_feature_names_out()
    pieces = transformed * classifier.coef_[0]

    contributions = {}
    for name, value in zip(names, pieces):
        original = next(f for f in FEATURES if name.split("__", 1)[1].startswith(f))
        contributions[original] = contributions.get(original, 0.0) + value
    result = pd.Series(contributions).rename(index=FEATURE_LABELS)
    return result, float(classifier.intercept_[0])


def what_if(model, applicant, column, values):
    """Model probability when ONE input changes and the others stay as entered."""
    rows = pd.concat([applicant] * len(values), ignore_index=True)
    rows[column] = values
    return pd.DataFrame({column: values, "probability": model.predict_proba(rows)[:, 1] * 100})


def what_if_line(data, column, title, current_value):
    # Line of probability vs one input, a dot for the current applicant and a 50% threshold line
    base = alt.Chart(data).encode(
        x=alt.X(f"{column}:Q", title=title),
        y=alt.Y("probability:Q", title="Shortlist probability (%)", scale=alt.Scale(domain=[0, 100])),
    )
    line = base.mark_line(color=BLUE, strokeWidth=3).encode(
        tooltip=[alt.Tooltip(f"{column}:Q", title=title), alt.Tooltip("probability:Q", format=".1f")])
    point = alt.Chart(data[data[column] == current_value]).mark_circle(
        size=140, color="#e48f6a", stroke="white", strokeWidth=2).encode(x=f"{column}:Q", y="probability:Q")
    rule = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[5, 4], color="#9aa3b8").encode(y="y:Q")
    return (rule + line + point).properties(height=240)


def what_if_bars(data, column, title, current_value, order):
    data = data.assign(current=np.where(data[column] == current_value, "Current input", "Other option"))
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X(f"{column}:N", sort=order, title=title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("probability:Q", title="Shortlist probability (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("current:N", scale=alt.Scale(domain=["Current input", "Other option"],
                                                      range=["#e9a98a", BLUE]), legend=None),
        tooltip=[f"{column}:N", alt.Tooltip("probability:Q", format=".1f")],
    )
    labels = bars.mark_text(dy=-8, fontSize=12, fontWeight="bold").encode(
        text=alt.Text("probability:Q", format=".1f"), color=alt.value(INK))
    rule = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[5, 4], color="#9aa3b8").encode(y="y:Q")
    return (bars + labels + rule).properties(height=240)


def rate_bars(data, x, y, order, color, title):
    bars = alt.Chart(data).mark_bar(color=color, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title="Shortlist rate (%)"),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=".1f")],
    )
    labels = bars.mark_text(dy=-8, color=INK).encode(text=alt.Text(f"{y}:Q", format=".1f"))
    return (bars + labels).properties(height=260, title=title)


# ------------------------------------------------------------------
# Startup: model, data and test-set predictions
# ------------------------------------------------------------------
ensure_model_and_data()
model = load_model()
clean_df, n_train, X_test, y_test, group_test = load_data_and_split()
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
test_accuracy = accuracy_score(y_test, y_pred)

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <h1>🧾 Job Applicant Shortlisting Classifier</h1>
      <p>Shortlist prediction with a fairness audit</p>
      <span class="chip"><b>Logistic Regression</b></span>
      <span class="chip">Test accuracy <b>{test_accuracy * 100:.1f}%</b></span>
      <span class="chip">Applicants <b>{len(clean_df)}</b> </span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_audit, tab_insights = st.tabs(
    ["🔍 Prediction", "⚖️ Fairness Audit", "📊 Insights"])

# ------------------------------------------------------------------
# TAB 1 - Applicant shortlist prediction
# ------------------------------------------------------------------
with tab_predict:
    st.markdown('<div class="section-label">Applicant details</div>', unsafe_allow_html=True)
    with st.container(border=True):
        col1, col2 = st.columns(2, gap="large")
        with col1:
            experience = st.slider("💼 Work experience (years)", 0.0, 15.0, 4.0, step=0.5)
            test_score = st.slider("📝 Test score (out of 100)", 0, 100, 65)
        with col2:
            skill_match = st.selectbox("🧩 Skill match with the job", SKILL_OPTIONS, index=1)
            education = st.selectbox("🎓 Education level", EDUCATION_OPTIONS, index=1)
        if st.button("Predict shortlisting", type="primary", width="stretch"):
            st.session_state["show_prediction"] = True

    if not st.session_state.get("show_prediction"):
        st.info("Enter the details and click **Predict shortlisting**.")
    else:
        # Every value below is computed by the saved model for the CURRENT inputs
        applicant = make_applicant(experience, test_score, skill_match, education)
        probability = float(model.predict_proba(applicant)[0, 1])
        prediction = int(model.predict(applicant)[0])   # default 0.5 threshold

        st.markdown('<div class="section-label">Result</div>', unsafe_allow_html=True)
        res_col, summary_col = st.columns([1.15, 1], gap="large")
        with res_col:
            css = "result-yes" if prediction == 1 else "result-no"
            title = "✅ Shortlist" if prediction == 1 else "❌ Do not shortlist"
            fill = "#8fcca6" if prediction == 1 else "#eea3a3"
            if 0.40 <= probability <= 0.60:
                badge = '<span class="badge badge-warn">Borderline</span>'
            elif prediction == 1:
                badge = '<span class="badge badge-ok">Strong match</span>'
            else:
                badge = '<span class="badge badge-no">Weak match</span>'
            st.markdown(
                f"""
                <div class="card {css}">
                  <div class="result-title">{title}</div>
                  <div class="muted" style="margin-top:.5rem">Shortlist probability</div>
                  <div class="result-prob">{probability * 100:.1f}%</div>
                  <div class="pbar"><div class="pfill" style="width:{probability * 100:.1f}%; background:{fill}"></div>
                    <div class="pmark"></div></div>
                  <div class="pscale"><span>0%</span><span>50%</span><span>100%</span></div>
                  {badge}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with summary_col:
            # How often similar past applicants were shortlisted (real records from the dataset)
            similar = clean_df[
                (clean_df["skill_match"] == skill_match) & (clean_df["education"] == education)
                & (clean_df["experience"].sub(experience).abs() <= 2)
                & (clean_df["test_score"].sub(test_score).abs() <= 10)
            ]
            if len(similar) >= 5:
                similar_text = (f"Similar past applicants shortlisted: "
                                f"<b>{similar[TARGET].mean() * 100:.0f}%</b> of {len(similar)}")
            else:
                similar_text = "Too few similar past applicants to compare"
            st.markdown(
                f"""
                <div class="card">
                  <div class="result-title" style="font-size:1.05rem">Applicant</div>
                  <div class="summary-row"><span>💼 Work experience</span><b>{experience:g} years</b></div>
                  <div class="summary-row"><span>📝 Test score</span><b>{test_score} / 100</b></div>
                  <div class="summary-row"><span>🧩 Skill match</span><b>{skill_match}</b></div>
                  <div class="summary-row"><span>🎓 Education level</span><b>{education}</b></div>
                  <div class="muted" style="margin-top:.6rem">📁 {similar_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Explanation derived from the trained model's coefficients
        st.markdown('<div class="section-label">What drove this prediction</div>',
                    unsafe_allow_html=True)
        # Contribution of each feature, taken from the model's coefficients
        contributions, intercept = explain_prediction(model, applicant)
        contrib_df = contributions.rename_axis("Feature").reset_index(name="Contribution")
        contrib_df["Effect"] = np.where(contrib_df["Contribution"] >= 0,
                                        "Raises chance", "Lowers chance")
        contrib_chart = alt.Chart(contrib_df).mark_bar(cornerRadius=5).encode(
            x=alt.X("Contribution:Q", title="Contribution to log-odds"),
            y=alt.Y("Feature:N", sort="-x", title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=200, labelFontSize=12)),
            color=alt.Color("Effect:N", scale=alt.Scale(
                domain=["Raises chance", "Lowers chance"], range=[GREEN, PINK]),
                legend=alt.Legend(orient="top", title=None)),
            tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.2f")],
        ).properties(height=alt.Step(42))
        st.altair_chart(contrib_chart, width="stretch")

        # What-if graphs: change ONE input, keep the others as entered
        st.markdown('<div class="section-label">What if one input changes? · '
                    '● current applicant · - - 50% threshold</div>', unsafe_allow_html=True)
        w1, w2 = st.columns(2, gap="large")
        with w1:
            exp_values = np.round(np.arange(0, 15.01, 0.5), 1)
            st.altair_chart(what_if_line(what_if(model, applicant, "experience", exp_values),
                                         "experience", "Work experience (years)", float(experience)),
                            width="stretch")
        with w2:
            score_values = np.arange(0, 101, 1).astype(float)
            st.altair_chart(what_if_line(what_if(model, applicant, "test_score", score_values),
                                         "test_score", "Test score", float(test_score)),
                            width="stretch")
        w3, w4 = st.columns(2, gap="large")
        with w3:
            st.altair_chart(what_if_bars(what_if(model, applicant, "skill_match", SKILL_OPTIONS),
                                         "skill_match", "Skill match", skill_match, SKILL_OPTIONS),
                            width="stretch")
        with w4:
            st.altair_chart(what_if_bars(what_if(model, applicant, "education", EDUCATION_OPTIONS),
                                         "education", "Education level", education, EDUCATION_OPTIONS),
                            width="stretch")

# ------------------------------------------------------------------
# TAB 2 - Fairness audit dashboard
# ------------------------------------------------------------------
with tab_audit:
    audit_df = pd.DataFrame({
        "group": group_test.values,
        "historical": y_test.values,
        "predicted": y_pred,
    })
    historical_rates = selection_rates(audit_df, "historical")
    predicted_rates = selection_rates(audit_df, "predicted")
    historical_gap = selection_gap(historical_rates)
    predicted_gap = selection_gap(predicted_rates)
    group_sizes = audit_df["group"].value_counts().sort_index()

    st.caption(f"Held-out test set · {len(audit_df)} applicants · group label not used by the model")

    # Model performance on the same test set (for context)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{test_accuracy * 100:.2f}%")
    m2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred):.3f}")

    st.markdown('<div class="section-label">Selection rates by group</div>', unsafe_allow_html=True)
    rate_cols = st.columns(4)
    for i, g in enumerate(historical_rates.index):
        rate_cols[i].metric(f"{g} · historical", f"{historical_rates[g]:.2f}%")
        rate_cols[i + 2].metric(f"{g} · predicted", f"{predicted_rates[g]:.2f}%")

    st.markdown('<div class="section-label">Comparison</div>',
                unsafe_allow_html=True)
    chart_data = pd.DataFrame({
        "Historical (%)": historical_rates,
        "Model-predicted (%)": predicted_rates,
    })
    chart_data.index.name = "Group"
    st.bar_chart(chart_data, stack=False, horizontal=True, color=["#b5c7f0", PEACH],
                 x_label="", y_label="Selection rate (%)", height=260)

    g1, g2 = st.columns(2)
    g1.metric("Historical selection rate gap", f"{historical_gap:.2f} pp",
              help="Highest group rate minus lowest group rate (percentage points).")
    g2.metric("Model-predicted selection rate gap", f"{predicted_gap:.2f} pp",
              help="Highest group rate minus lowest group rate (percentage points).")

    with st.expander("Detailed table"):
        detail = audit_df.groupby("group").apply(
            lambda d: pd.Series({
                "Test applicants": len(d),
                "Historically shortlisted": int(d["historical"].sum()),
                "Model shortlisted": int(d["predicted"].sum()),
                "Historical rate (%)": round(d["historical"].mean() * 100, 2),
                "Predicted rate (%)": round(d["predicted"].mean() * 100, 2),
                "Accuracy (%)": round(accuracy_score(d["historical"], d["predicted"]) * 100, 2),
                "Recall (%)": round(recall_score(d["historical"], d["predicted"], zero_division=0) * 100, 2),
            }), include_groups=False)
        st.dataframe(detail, width="stretch")

    # Short interpretation built from the computed numbers
    st.info(f"**{historical_rates.idxmax()}** has the higher selection rate: gap of **{historical_gap:.2f} pp** "
            f"historically and **{predicted_gap:.2f} pp** for the model. A gap is a fairness concern to "
            "investigate, not proof of discrimination; a small gap does not prove fairness.")

# ------------------------------------------------------------------
# TAB 3 - Data and model insights (all graphs computed from the dataset and the model)
# ------------------------------------------------------------------
with tab_insights:

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Applicants (after removing duplicates)", len(clean_df))
    k2.metric("Overall shortlist rate", f"{clean_df[TARGET].mean() * 100:.1f}%")
    k3.metric("Training / test rows", f"{n_train} / {len(X_test)}")
    k4.metric("Test accuracy", f"{test_accuracy * 100:.1f}%")

    st.markdown('<div class="section-label">Shortlist rate by feature</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        skill_rates = (clean_df.groupby("skill_match")[TARGET].mean() * 100).reset_index(name="rate")
        st.altair_chart(rate_bars(skill_rates, "skill_match", "rate", SKILL_OPTIONS, GREEN,
                                  "Shortlist rate by skill match"), width="stretch")
    with c2:
        edu_rates = (clean_df.groupby("education")[TARGET].mean() * 100).reset_index(name="rate")
        st.altair_chart(rate_bars(edu_rates, "education", "rate", EDUCATION_OPTIONS, BLUE,
                                  "Shortlist rate by education"), width="stretch")

    outcome_df = clean_df.assign(Outcome=np.where(clean_df[TARGET] == 1, "Shortlisted", "Not shortlisted"))
    outcome_colors = alt.Scale(domain=["Not shortlisted", "Shortlisted"], range=[PINK, GREEN])
    c3, c4 = st.columns(2, gap="large")
    for col, feature, title, step in [(c3, "experience", "Work experience (years)", 1),
                                      (c4, "test_score", "Test score", 5)]:
        with col:
            hist = alt.Chart(outcome_df.dropna(subset=[feature])).mark_bar(opacity=0.85).encode(
                x=alt.X(f"{feature}:Q", bin=alt.Bin(step=step), title=title),
                y=alt.Y("count():Q", title="Applicants", stack=True),
                color=alt.Color("Outcome:N", scale=outcome_colors, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Outcome", "count()"],
            ).properties(height=260, title=f"{title} distribution by outcome")
            st.altair_chart(hist, width="stretch")

    st.markdown('<div class="section-label">Model evaluation (test set)</div>',
                unsafe_allow_html=True)
    c5, c6 = st.columns(2, gap="large")
    with c5:
        cm = confusion_matrix(y_test, y_pred)
        labels = ["Not shortlisted", "Shortlisted"]
        cm_df = pd.DataFrame([(labels[i], labels[j], int(cm[i, j])) for i in range(2) for j in range(2)],
                             columns=["Actual", "Predicted", "Count"])
        heat = alt.Chart(cm_df).mark_rect(cornerRadius=6).encode(
            x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Actual:N", sort=labels),
            color=alt.Color("Count:Q", scale=alt.Scale(range=["#eef1f8", "#8fa8de"]), legend=None),
        )
        text = heat.mark_text(fontSize=22, fontWeight="bold").encode(text="Count:Q", color=alt.value(INK))
        st.altair_chart((heat + text).properties(height=280, title="Confusion matrix (test set)"),
                        width="stretch")
    with c6:
        names = model.named_steps["preprocessor"].get_feature_names_out()
        coef_df = pd.DataFrame({
            "Feature": [n.split("__", 1)[1] for n in names],
            "Coefficient": model.named_steps["classifier"].coef_[0],
        })
        coef_df["Direction"] = np.where(coef_df["Coefficient"] >= 0, "Raises chance", "Lowers chance")
        coef_chart = alt.Chart(coef_df).mark_bar(cornerRadius=4).encode(
            x=alt.X("Coefficient:Q"),
            y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises chance", "Lowers chance"],
                                                           range=[GREEN, PINK]), legend=None),
            tooltip=["Feature", alt.Tooltip("Coefficient:Q", format="+.3f")],
        ).properties(height=280, title="Learned Logistic Regression coefficients")
        st.altair_chart(coef_chart, width="stretch")

    proba_df = pd.DataFrame({
        "Probability": y_proba * 100,
        "Actual outcome": np.where(y_test.values == 1, "Shortlisted", "Not shortlisted"),
    })
    proba_chart = alt.Chart(proba_df).mark_bar(opacity=0.75).encode(
        x=alt.X("Probability:Q", bin=alt.Bin(step=5), title="Predicted shortlist probability (%)"),
        y=alt.Y("count():Q", title="Test applicants", stack=None),
        color=alt.Color("Actual outcome:N", scale=outcome_colors, legend=alt.Legend(orient="bottom", title=None)),
    )
    threshold = alt.Chart(pd.DataFrame({"x": [50]})).mark_rule(strokeDash=[5, 4], color="#7b86a3").encode(x="x:Q")
    st.altair_chart((proba_chart + threshold).properties(
        height=260, title="Predicted probabilities on the test set"), width="stretch")
