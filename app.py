"""Customer churn scorer.

A small Streamlit front end for the logistic regression in
03_logistic_regression_churn.py. It trains on churn-bigml-80.csv, scores the
held-out churn-bigml-20.csv, and lets you look at one customer at a time, move
the decision threshold, and see what the model gets wrong.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_PATH = "churn-bigml-80.csv"
TEST_PATH = "churn-bigml-20.csv"
TARGET = "Churn"
CATEGORICAL = ["State", "International plan", "Voice mail plan"]

st.set_page_config(page_title="Customer churn scorer", page_icon="📉", layout="wide")


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def fit_model(train: pd.DataFrame):
    numeric = [c for c in train.columns if c not in CATEGORICAL + [TARGET]]
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", StandardScaler(), numeric),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", prep),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    )
    pipe.fit(train.drop(columns=[TARGET]), train[TARGET].astype(int))
    return pipe, numeric


def pretty_name(encoded: str) -> str:
    """Turn 'num__Total day minutes' or 'cat__State_KS' into something readable."""
    body = encoded.split("__", 1)[1]
    if body.startswith("State_"):
        return f"State = {body[len('State_'):]}"
    if body.startswith("International plan_"):
        return f"International plan = {body[len('International plan_'):]}"
    if body.startswith("Voice mail plan_"):
        return f"Voice mail plan = {body[len('Voice mail plan_'):]}"
    return body


def contributions(pipe, row: pd.DataFrame) -> pd.DataFrame:
    """Log-odds contribution of every encoded feature for one customer."""
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    encoded = prep.transform(row)
    names = prep.get_feature_names_out()
    values = np.asarray(encoded)[0] * model.coef_[0]
    table = pd.DataFrame(
        {"feature": [pretty_name(n) for n in names], "contribution": values}
    )
    table = table[table["contribution"].abs() > 1e-9]
    return table.sort_values("contribution", key=lambda s: s.abs(), ascending=False)


def raw_value(row: pd.Series, label: str):
    if label.startswith("State = "):
        return row.get("State")
    if label.startswith("International plan = "):
        return row.get("International plan")
    if label.startswith("Voice mail plan = "):
        return row.get("Voice mail plan")
    value = row.get(label)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:,.1f}".rstrip("0").rstrip(".")
    return value


# ---------------------------------------------------------------- data + model
train = load_csv(TRAIN_PATH)
test = load_csv(TEST_PATH)
pipe, numeric_features = fit_model(train)

st.title("Customer churn scorer")
st.caption(
    "Logistic regression trained on churn-bigml-80.csv (2,666 customers) and scored on "
    "the held-out churn-bigml-20.csv (667 customers). Churn is 14.2% of the test file."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Data")
    source = st.radio(
        "Score",
        ["Bundled test file", "Upload a CSV"],
        help="The bundled file is the repo's own 20% hold-out. An upload must have the same columns.",
    )
    uploaded = None
    if source == "Upload a CSV":
        uploaded = st.file_uploader("CSV with the same 19 columns", type="csv")

    st.divider()
    st.subheader("Decision threshold")
    threshold = st.slider(
        "Flag a customer as at risk above",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="A customer is flagged when the model's churn probability is at or above this value.",
    )
    st.caption(
        "The model is trained with balanced class weights, so 0.50 is not the same as "
        "the 14% churn rate in the data. Moving the slider trades precision for recall."
    )

# ---------------------------------------------------------------- pick the data to show
if source == "Upload a CSV":
    if uploaded is None:
        st.info("Upload a CSV in the sidebar to score your own customers. Showing the bundled test file until then.")
        scored = test.copy()
        scored["probability"] = pipe.predict_proba(test.drop(columns=[TARGET]))[:, 1]
    else:
        try:
            custom = pd.read_csv(uploaded)
        except Exception as exc:  # noqa: BLE001 - surface the parse error to the user
            st.error(f"Could not read that file: {exc}")
            st.stop()
        missing = [c for c in CATEGORICAL + numeric_features if c not in custom.columns]
        if missing:
            st.error("This file is missing these columns: " + ", ".join(missing))
            st.stop()
        scored = custom.copy()
        scored["probability"] = pipe.predict_proba(custom[CATEGORICAL + numeric_features])[:, 1]
else:
    scored = test.copy()
    scored["probability"] = pipe.predict_proba(test.drop(columns=[TARGET]))[:, 1]

has_truth = TARGET in scored.columns
truth = scored[TARGET].astype(int) if has_truth else None
flagged = scored["probability"] >= threshold

# ---------------------------------------------------------------- headline numbers
if has_truth:
    auc = roc_auc_score(truth, scored["probability"])
    accuracy = float((flagged.astype(int) == truth).mean())
    caught = recall_score(truth, flagged.astype(int), zero_division=0)
    precision = precision_score(truth, flagged.astype(int), zero_division=0)
    cols = st.columns(4)
    cols[0].metric("AUC", f"{auc:.3f}", help="Ranking quality across every threshold. 0.5 is a coin toss.")
    cols[1].metric(
        "Accuracy at this threshold",
        f"{accuracy:.1%}",
        help="Share of customers classified correctly right now.",
    )
    cols[2].metric("Churners caught", f"{caught:.1%}", help="Recall on the customers who actually left.")
    cols[3].metric("Precision when flagged", f"{precision:.1%}", help="How many flagged customers really churned.")
else:
    st.metric("Customers scored", f"{len(scored):,}")

st.divider()

# ---------------------------------------------------------------- one customer
st.header("One customer")

picker = scored.reset_index(drop=True)
labels = [
    f"Row {i + 1} · {row['State']} · {row['Customer service calls']} service calls · "
    f"{row['Total day minutes']:.0f} day minutes"
    for i, row in picker.iterrows()
]
choice = st.selectbox("Pick a customer", range(len(picker)), format_func=lambda i: labels[i])
customer = picker.loc[[choice]]
row = customer.iloc[0]
probability = float(row["probability"])

left, right = st.columns([1, 2])
with left:
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Churn probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#d1495b" if probability >= threshold else "#4c78a8"},
                "threshold": {
                    "line": {"color": "#333", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    gauge.update_layout(height=240, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
    if has_truth:
        st.caption(f"Actually churned: {'yes' if int(row[TARGET]) == 1 else 'no'}")
    st.caption(f"Flagged at the {threshold:.0%} threshold: {'yes' if probability >= threshold else 'no'}")

with right:
    contrib = contributions(pipe, customer[CATEGORICAL + numeric_features]).head(8)
    contrib = contrib.assign(
        label=[
            r.feature if " = " in r.feature else f"{r.feature} = {raw_value(row, r.feature)}"
            for r in contrib.itertuples()
        ],
    )
    contrib = contrib.sort_values("contribution")
    bars = go.Figure(
        go.Bar(
            x=contrib["contribution"],
            y=contrib["label"],
            orientation="h",
            marker_color=["#4c78a8" if v < 0 else "#d1495b" for v in contrib["contribution"]],
            hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
        )
    )
    bars.update_layout(
        title="What pushed this prediction",
        xaxis_title="log-odds contribution (red pushes toward churn, blue away)",
        height=330,
        margin=dict(l=10, r=10, t=48, b=10),
    )
    st.plotly_chart(bars, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Each bar is the feature's coefficient multiplied by its standardised value. "
        "They add up with the model's intercept to the customer's log-odds of churning."
    )

st.divider()

# ---------------------------------------------------------------- threshold + errors
st.header("Where the threshold sits")
st.caption("Every customer in the file is scored; the threshold decides who gets flagged.")

if has_truth:
    tn, fp, fn, tp = confusion_matrix(truth, flagged.astype(int), labels=[0, 1]).ravel()
    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actually stayed", "Actually churned"],
        columns=["Not flagged", "Flagged"],
    )
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.dataframe(matrix, use_container_width=True)
        st.caption(
            f"At {threshold:.0%}: {tp} churners caught, {fn} missed, {fp} false alarms, {tn} correctly left alone."
        )
    with col_b:
        thresholds = np.linspace(0.05, 0.95, 91)
        rows = []
        for t in thresholds:
            flags = (scored["probability"] >= t).astype(int)
            rows.append(
                {
                    "threshold": t,
                    "precision": precision_score(truth, flags, zero_division=0),
                    "recall": recall_score(truth, flags, zero_division=0),
                }
            )
        curve = pd.DataFrame(rows)
        line = go.Figure()
        line.add_scatter(x=curve["threshold"], y=curve["recall"], name="Recall (churners caught)", line=dict(color="#d1495b"))
        line.add_scatter(x=curve["threshold"], y=curve["precision"], name="Precision", line=dict(color="#4c78a8"))
        line.add_vline(x=threshold, line_dash="dash", line_color="#333")
        line.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=24, b=10),
            xaxis_title="threshold",
            yaxis_title="score",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(line, use_container_width=True, config={"displayModeBar": False})
else:
    st.caption("No Churn column in the uploaded file, so there is nothing to score the errors against.")

st.divider()

# ---------------------------------------------------------------- the model
st.header("The model itself")
col_roc, col_coef = st.columns([1, 1])

with col_roc:
    if has_truth:
        fpr, tpr, _ = roc_curve(truth, scored["probability"])
        roc = go.Figure()
        roc.add_scatter(x=fpr, y=tpr, name=f"Logistic regression (AUC {auc:.3f})", line=dict(color="#d1495b", width=2))
        roc.add_scatter(x=[0, 1], y=[0, 1], name="Coin toss", line=dict(color="#8a8f98", dash="dash"))
        roc.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=24, b=10),
            xaxis_title="false positive rate",
            yaxis_title="true positive rate",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(roc, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            f"Accuracy at 0.50 is {float(((scored['probability'] >= 0.5).astype(int) == truth).mean()):.1%}, "
            f"below the {float(1 - truth.mean()):.1%} you get by always answering 'stayed'. "
            "The balanced class weights buy recall on churners at the cost of that headline accuracy."
        )

with col_coef:
    coefs = pd.Series(pipe.named_steps["model"].coef_[0], index=pipe.named_steps["prep"].get_feature_names_out())
    coefs.index = [pretty_name(i) for i in coefs.index]
    top = pd.concat([coefs.nlargest(6), coefs.nsmallest(6)]).sort_values()
    coef_fig = go.Figure(
        go.Bar(
            x=top.values,
            y=top.index,
            orientation="h",
            marker_color=["#4c78a8" if v < 0 else "#d1495b" for v in top.values],
        )
    )
    coef_fig.update_layout(
        title="Strongest coefficients, all 71 encoded features",
        xaxis_title="coefficient (log-odds per standard deviation)",
        height=360,
        margin=dict(l=10, r=10, t=48, b=10),
    )
    st.plotly_chart(coef_fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Fit once on the 80% file. State is one-hot encoded, the rest are standardised, "
        "so a coefficient is the change in log-odds per standard deviation."
    )

st.divider()

# ---------------------------------------------------------------- scored table
st.header("Everyone, sorted by risk")
show = scored.assign(flagged=flagged)[
    ["probability", "flagged", "State", "Customer service calls", "Total day minutes", "International plan", "Churn"]
    if has_truth
    else ["probability", "flagged", "State", "Customer service calls", "Total day minutes", "International plan"]
].sort_values("probability", ascending=False)
st.dataframe(
    show.rename(columns={"probability": "churn probability", "flagged": "flagged", "Churn": "actually churned"}),
    use_container_width=True,
    hide_index=True,
)
st.caption(
    "The CSV has no customer ID column, so rows are identified by their position in the file. "
    "churn-bigml-20.csv holds 667 customers."
)
