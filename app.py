"""Customer Churn Predictor - Team 25 (Binary Brains), Intro to ML final exam.

Run on a laptop:  streamlit run app.py
The app only LOADS the saved model (model.joblib). It never trains the model again.
The look (colors, fonts) is set in .streamlit/config.toml and in the CSS below.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from churn_features import RAW_COLUMNS  # joblib needs this file to load the model

HERE = Path(__file__).parent
st.set_page_config(page_title="Churn prediction · Team 25", page_icon=":material/insights:", layout="wide")

# ======================================================================= style
st.html("""<style>
[data-testid="stMainBlockContainer"], .block-container {max-width: 1240px; padding-top: 2.2rem;}
.eyebrow {font-size: 12px; font-weight: 500; letter-spacing: .08em; text-transform: uppercase; color: #71717A;}
.hero-title {font-size: 40px; font-weight: 600; letter-spacing: -0.03em; line-height: 1.1; color: #09090B; margin: 8px 0 8px;}
.hero-sub {font-size: 16px; color: #52525B; max-width: 760px; line-height: 1.55; margin: 0;}
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 22px 0 6px;}
.kpi {border: 1px solid #E4E4E7; border-radius: 12px; padding: 14px 16px; background: #fff;}
.kpi .label {font-size: 13px; color: #71717A;}
.kpi .value {font-size: 28px; font-weight: 600; letter-spacing: -0.02em; color: #09090B; line-height: 1.25;
             margin-top: 4px; font-variant-numeric: tabular-nums;}
.kpi .sub {font-size: 12px; color: #A1A1AA; margin-top: 2px;}
.badge {display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; border-radius: 999px;
        font-size: 12px; font-weight: 500; border: 1px solid; white-space: nowrap; line-height: 1.6;}
.badge .dot {width: 6px; height: 6px; border-radius: 50%; background: currentColor;}
.badge.red {color: #B91C1C; background: #FEF2F2; border-color: #FECACA;}
.badge.green {color: #047857; background: #ECFDF5; border-color: #A7F3D0;}
.badge.amber {color: #B45309; background: #FFFBEB; border-color: #FDE68A;}
.badge.gray {color: #3F3F46; background: #F4F4F5; border-color: #E4E4E7;}
.badge.indigo {color: #4338CA; background: #EEF2FF; border-color: #C7D2FE;}
.card {border: 1px solid #E4E4E7; border-radius: 14px; padding: 20px 22px; background: #fff;
       box-shadow: 0 1px 2px rgba(24, 24, 27, .04);}
.between {display: flex; justify-content: space-between; align-items: center; gap: 12px;}
.verdict {font-size: 34px; font-weight: 600; letter-spacing: -0.025em; margin: 12px 0 4px; line-height: 1.15;}
.verdict.red {color: #B91C1C;} .verdict.green {color: #047857;}
.desc {font-size: 14px; color: #52525B; line-height: 1.55;}
.votes {display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin: 18px 0 8px;}
.votes span {height: 8px; border-radius: 999px; background: #E4E4E7;}
.votes span.on {background: #EF4444;}
.meta {font-size: 12px; color: #71717A;}
.num {font-variant-numeric: tabular-nums;}
.truth {margin-top: 16px; padding-top: 14px; border-top: 1px solid #F4F4F5; font-size: 14px; color: #52525B;}
.note {margin-top: 10px; font-size: 13px; color: #71717A; line-height: 1.5;}
.list {border: 1px solid #E4E4E7; border-radius: 14px; background: #fff; overflow: hidden; margin-top: 14px;}
.list .head {padding: 12px 16px; font-size: 14px; font-weight: 600; color: #09090B;}
.list .head span {font-weight: 400; color: #A1A1AA; font-size: 12px;}
.list .row {padding: 10px 16px; border-top: 1px solid #F4F4F5; font-size: 14px; color: #27272A;}
.list .right {display: flex; align-items: center; gap: 10px;}
.list .badge {min-width: 64px; justify-content: center;}
.flip {font-size: 12px; font-weight: 500; color: #4F46E5; min-width: 62px; text-align: right;}
.flip.none {color: #D4D4D8;}
.empty {border: 1px dashed #D4D4D8; border-radius: 14px; padding: 40px 24px; text-align: center;}
.empty .t {font-size: 15px; font-weight: 600; color: #09090B;} .empty .d {font-size: 14px; color: #71717A; margin-top: 6px;}
.section-title {font-size: 14px; font-weight: 600; color: #09090B; margin-bottom: 2px;}
.page-title {font-size: 22px; font-weight: 600; letter-spacing: -0.02em; color: #09090B; margin: 4px 0 4px;}
.page-sub {font-size: 14px; color: #71717A; margin: 0 0 4px; max-width: 760px; line-height: 1.55;}
.callout {border: 1px solid #E4E4E7; background: #FAFAFA; border-radius: 12px; padding: 12px 16px;
          font-size: 14px; color: #3F3F46; line-height: 1.55;}
[data-testid="stButtonGroup"] button[aria-checked="true"] {background: #18181B !important;
  border-color: #18181B !important;}
[data-testid="stButtonGroup"] button[aria-checked="true"] * {color: #FFFFFF !important;}
@media (max-width: 640px) {
  .hero-title {font-size: 30px;}
  .kpi-grid {grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;}
  .kpi .value {font-size: 22px;}
  .verdict {font-size: 28px;}
}
.footer {margin-top: 36px; padding-top: 16px; border-top: 1px solid #F4F4F5; font-size: 12px; color: #A1A1AA;}
</style>""")


def badge(text, tone="gray", dot=True):
    return f'<span class="badge {tone}">{"<span class=dot></span>" if dot else ""}{text}</span>'


def kpi_grid(items):
    cards = "".join(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                    f'<div class="sub">{sub}</div></div>' for label, value, sub in items)
    return f'<div class="kpi-grid">{cards}</div>'


# ======================================================================= load
@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_rows(file_name):
    return pd.read_csv(HERE / file_name, index_col="Row")


model = load_model()
train_rows = load_rows("train_data.csv")      # 2,280 customers the model learned from
test_rows = load_rows("test_data.csv")        # 570 customers the model never saw
LOW, HIGH = train_rows[RAW_COLUMNS].min(), train_rows[RAW_COLUMNS].max()


def predict(X):
    """Prediction (0 = stay, 1 = churn) and how many of the 5 neighbours left."""
    prediction = model.predict(X)
    votes = np.rint(model.predict_proba(X)[:, 1] * 5).astype(int)
    return prediction, votes


@st.cache_data
def test_results():
    prediction, _ = predict(test_rows[RAW_COLUMNS])
    y = test_rows["Churn"]
    return {
        "F1": f1_score(y, prediction), "Precision": precision_score(y, prediction),
        "Recall": recall_score(y, prediction), "Accuracy": accuracy_score(y, prediction),
        "cm": confusion_matrix(y, prediction),
    }


results = test_results()
TN, FP, FN, TP = (int(v) for v in results["cm"].ravel())

# ======================================================================= inputs
EXAMPLES = {   # real customers from the TEST set
    "Loyal customer": 187,
    "Unhappy customer": 2976,
    "Silent churner (model mistake)": 2676,
}


def load_customer(row, name):
    for col in RAW_COLUMNS:
        value = test_rows.loc[row, col]
        st.session_state[col] = float(value) if col == "Customer Value" else int(value)
    st.session_state["loaded"] = {
        "name": name, "row": int(row), "actual": int(test_rows.loc[row, "Churn"]),
        "values": tuple(st.session_state[c] for c in RAW_COLUMNS),
    }


def load_example():
    name = st.session_state["example"]
    load_customer(EXAMPLES[name], name)


def load_random():
    row = np.random.default_rng().choice(test_rows.index)
    load_customer(row, "Random test customer")


if "loaded" not in st.session_state:          # first visit: show example 1
    st.session_state["example"] = list(EXAMPLES)[0]
    load_example()

YES_NO = {0: "No", 1: "Yes"}
STATUS = {1: "Active", 2: "Non-active"}
TARIFF = {1: "Pay as you go", 2: "Contractual"}
AGE = {1: "Group 1 · about 15", 2: "Group 2 · about 25", 3: "Group 3 · about 30",
       4: "Group 4 · about 45", 5: "Group 5 · about 55"}

# ======================================================================= header
st.html(f"""
<div class="eyebrow">Team 25 · Binary Brains · Intro to Machine Learning</div>
<div class="hero-title">Customer churn prediction</div>
<p class="hero-sub">Predict whether a telecom customer will leave or stay. K-nearest neighbours (k = 5),
trained on 2,280 customers of an Iranian telecom operator and tested on 570 customers it never saw.</p>
""" + kpi_grid([
    ("Model", "KNN · k = 5", "Chosen by 5-fold CV F1"),
    ("Test F1 score", f"{results['F1']:.3f}", f"Accuracy {results['Accuracy']:.1%}"),
    ("Churners found", f"{TP} / {TP + FN}", f"{FP} false alarms in {TN + FP} stayers"),
    ("Customers", "2,850", "15.6% of them left"),
]))

tab_one, tab_many, tab_perf, tab_how = st.tabs(["Predict", "Batch scoring", "Model performance", "How it works"])

# ======================================================================= tab 1
with tab_one:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        pick, rand = st.columns([3, 2], vertical_alignment="bottom")
        pick.selectbox("Example customer", list(EXAMPLES), key="example", on_change=load_example)
        rand.button("Random test customer", icon=":material/shuffle:", on_click=load_random, width="stretch",
                    help="Loads a real customer from the 570 test customers the model never saw.")

        current = tuple(st.session_state[c] for c in RAW_COLUMNS)
        loaded = st.session_state["loaded"]
        is_loaded = current == loaded["values"]
        st.html(badge(f"{loaded['name']} · test row {loaded['row']} · not seen in training", "gray")
                if is_loaded else badge("Custom input", "indigo"))

        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.html('<div class="section-title">Profile</div>')
            st.segmented_control("Complains", [0, 1], key="Complains", format_func=YES_NO.get,
                                 required=True, width="stretch", help="Did the customer make a complaint?")
            st.segmented_control("Status", [1, 2], key="Status", format_func=STATUS.get,
                                 required=True, width="stretch", help="Active or non-active customer.")
            st.segmented_control("Tariff plan", [1, 2], key="Tariff Plan", format_func=TARIFF.get,
                                 required=True, width="stretch")
            st.selectbox("Age group", [1, 2, 3, 4, 5], key="Age Group", format_func=AGE.get)
            st.slider("Subscription length (months)", 1, 60, key="Subscription Length",
                      help="How many months the customer has been with the company.")
            st.slider("Charge amount (0 = lowest, 10 = highest)", 0, 10, key="Charge Amount")
        with c2, st.container(border=True):
            st.html('<div class="section-title">Usage · first 9 months</div>')
            st.number_input("Call failures", 0, 200, step=1, key="Call Failure",
                            help="Dataset column: Call Failure.")
            st.number_input("Calls", 0, 1000, step=1, key="Frequency of use",
                            help="Dataset column: Frequency of use (number of calls).")
            st.number_input("Call time (seconds)", 0, 100000, step=10, key="Seconds of Use",
                            help="Dataset column: Seconds of Use.")
            st.number_input("SMS sent", 0, 3000, step=1, key="Frequency of SMS",
                            help="Dataset column: Frequency of SMS.")
            st.number_input("Distinct numbers called", 0, 500, step=1, key="Distinct Called Numbers",
                            help="Dataset column: Distinct Called Numbers.")
            st.number_input("Customer value", 0.0, 10000.0, step=10.0, format="%.2f", key="Customer Value",
                            help="The company's value score for this customer (0 to 2,165 in the data).")

        if st.button("Predict churn", type="primary", icon=":material/arrow_forward:",
                     icon_position="right", width="stretch"):
            st.session_state["result_for"] = current
            p_now, v_now = predict(pd.DataFrame([dict(zip(RAW_COLUMNS, current))]))
            st.toast(f"{'Likely to churn' if p_now[0] == 1 else 'Likely to stay'} · {v_now[0]}/5 similar customers left",
                     icon=":material/warning:" if p_now[0] == 1 else ":material/check_circle:")

    with right:
        if st.session_state.get("result_for") != current:
            st.html('<div class="empty"><div class="t">No prediction yet</div>'
                    '<div class="d">Fill in the customer details and press <b>Predict churn</b>.</div></div>')
        else:
            customer = pd.DataFrame([dict(zip(RAW_COLUMNS, current))])
            prediction, votes = predict(customer)
            prediction, votes = int(prediction[0]), int(votes[0])
            tone = "red" if prediction == 1 else "green"
            risk = ("High risk", "red") if votes >= 4 else ("Medium risk", "amber") if votes >= 2 else ("Low risk", "green")

            truth = ""
            if is_loaded:
                actual = "Left" if loaded["actual"] == 1 else "Stayed"
                correct = loaded["actual"] == prediction
                truth = (f'<div class="truth between"><span>Actual outcome (test set)</span><span class="right" '
                         f'style="display:flex;gap:8px">{badge(actual, "gray", dot=False)}'
                         f'{badge("Correct" if correct else "Incorrect", "green" if correct else "red")}</span></div>')
                if not correct:
                    truth += ('<div class="note">Known limitation: some customers leave without warning signs '
                              '(no complaint, normal usage). The model misses 21 of 89 such churners.</div>')
            segments = "".join(f'<span class="{"on" if i < votes else ""}"></span>' for i in range(5))
            st.html(f"""<div class="card">
<div class="between"><span class="eyebrow">Prediction</span>{badge(*risk)}</div>
<div class="verdict {tone}">{"Likely to churn" if prediction == 1 else "Likely to stay"}</div>
<div class="desc">{votes} of the 5 most similar customers in the training data left.
The model predicts churn when 3 or more of them left.</div>
<div class="votes">{segments}</div>
<div class="between meta"><span>Nearest-neighbour vote</span><span class="num">{votes}/5 left · churn score {votes * 20}%</span></div>
{truth}</div>""")

            outside = [c for c in RAW_COLUMNS if not LOW[c] <= customer[c].iloc[0] <= HIGH[c]]
            if outside:
                st.warning("Outside the range of the training data, so the prediction is less reliable: "
                           + ", ".join(outside), icon=":material/info:")
            if current[RAW_COLUMNS.index("Frequency of use")] == 0 and \
                    current[RAW_COLUMNS.index("Seconds of Use")] > 0:
                st.warning("0 calls but more than 0 seconds of calls is an unusual combination.",
                           icon=":material/info:")

            # ---------- what if: change one thing, predict again
            c = dict(zip(RAW_COLUMNS, current))
            scenarios = [
                ("Had complained" if c["Complains"] == 0 else "Had not complained",
                 {"Complains": 1 - c["Complains"]}),
                ("Were non-active" if c["Status"] == 1 else "Were active",
                 {"Status": 3 - c["Status"]}),
                ("Had a contractual plan" if c["Tariff Plan"] == 1 else "Had pay as you go",
                 {"Tariff Plan": 3 - c["Tariff Plan"]}),
            ]
            if c["Frequency of use"] > 0:
                scenarios.append(("Stopped calling",
                                  {"Frequency of use": 0, "Seconds of Use": 0, "Distinct Called Numbers": 0}))
            if c["Subscription Length"] > 12:
                scenarios.append(("Were new (6 months)", {"Subscription Length": 6}))
            p_if, v_if = predict(pd.DataFrame([{**c, **change} for _, change in scenarios]))
            rows = "".join(
                f'<div class="row between"><span><span class="meta">…</span> {name.lower()}</span><span class="right">'
                f'<span class="meta num">{v}/5</span>'
                f'{badge("Churn", "red") if p == 1 else badge("Stay", "green")}'
                f'<span class="flip{"" if p != prediction else " none"}">{"Flips" if p != prediction else "Same"}</span>'
                f'</span></div>'
                for (name, _), p, v in zip(scenarios, p_if, v_if))
            st.html(f'<div class="list"><div class="head">What if the customer… <span>· one change at a time</span></div>'
                    f'{rows}</div>')

            with st.expander("Nearest neighbours in the training data", icon=":material/group:"):
                features = model[:-1].transform(customer)          # same steps as in training
                distances, idx = model[-1].kneighbors(features)
                neighbours = train_rows.iloc[idx[0]].copy()
                neighbours.insert(0, "Outcome", neighbours.pop("Churn").map({1: "Left", 0: "Stayed"}))
                neighbours.insert(1, "Distance", distances[0].round(2))
                st.dataframe(neighbours, width="stretch",
                             column_config={"Distance": st.column_config.NumberColumn(format="%.2f")})
                st.caption("Distance is measured after StandardScaler. Smaller means more similar.")

# ======================================================================= tab 2
with tab_many:
    st.html('<div class="page-title">Batch scoring</div><p class="page-sub">Upload a CSV with the 12 input '
            'columns of our dataset. Customers are sorted by churn score, so the company knows whom to contact '
            'first. If the file has a <b>Churn</b> column, predictions are checked against it.</p>')
    sample = pd.concat([test_rows[test_rows["Churn"] == 1].sample(8, random_state=7),
                        test_rows[test_rows["Churn"] == 0].sample(17, random_state=7)])
    sample = sample.sample(frac=1, random_state=7).reset_index()      # shuffle
    b1, b2, _ = st.columns([2, 2, 3], vertical_alignment="center")
    b1.download_button("Download sample CSV", sample.to_csv(index=False), "sample_customers.csv", "text/csv",
                       icon=":material/download:", width="stretch",
                       help="25 real test customers, 8 of them left.")
    use_sample = b2.toggle("Use the sample file")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    def batch(df):
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        missing = [c for c in RAW_COLUMNS if c not in df.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing), icon=":material/error:")
            st.caption("Needed columns: " + ", ".join(RAW_COLUMNS))
            return
        X = df[RAW_COLUMNS].apply(pd.to_numeric, errors="coerce")
        ok = X.notna().all(axis=1)
        if not ok.all():
            st.warning(f"{int((~ok).sum())} rows have empty or non-number values and were skipped.",
                       icon=":material/info:")
        if not ok.any():
            st.error("No rows to predict.", icon=":material/error:")
            return
        prediction, votes = predict(X[ok])
        out = df[ok].copy()
        out.insert(0, "Prediction", np.where(prediction == 1, "Churn", "Stay"))
        out.insert(1, "Churn score", votes)
        out = out.sort_values("Churn score", ascending=False, kind="stable")

        items = [("Customers scored", f"{len(out)}", "rows in the file"),
                 ("Predicted churners", f"{int(prediction.sum())}", f"{prediction.mean():.0%} of customers")]
        if "Churn" in df.columns:
            y = pd.to_numeric(df.loc[ok, "Churn"], errors="coerce")
            known = y.isin([0, 1]).values
            if known.any():
                items.append(("Correct predictions", f"{(prediction[known] == y[known].values).mean():.0%}",
                              f"checked on {int(known.sum())} labelled rows"))
        st.html(kpi_grid(items))
        styled = out.style.map(lambda v: "color:#B91C1C;background-color:#FEF2F2;font-weight:500" if v == "Churn"
                               else "color:#047857;background-color:#ECFDF5;font-weight:500", subset=["Prediction"])
        st.dataframe(styled, hide_index=True, width="stretch", column_config={
            "Churn score": st.column_config.ProgressColumn(format="%d/5", min_value=0, max_value=5,
                                                           help="How many of the 5 nearest customers left."),
            "Customer Value": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download predictions", out.to_csv(index=False), "churn_predictions.csv",
                           "text/csv", icon=":material/download:")

    if uploaded is not None:
        try:
            batch(pd.read_csv(uploaded))
        except Exception:
            st.error("Could not read this file. Please upload a normal CSV file.", icon=":material/error:")
    elif use_sample:
        batch(sample)

# ======================================================================= tab 3
with tab_perf:
    st.html('<div class="page-title">Model performance</div><p class="page-sub">Calculated live by this app with '
            'the saved model on the 570 test customers (20% of the data) that were never used in training.</p>'
            + kpi_grid([
                ("F1 score", f"{results['F1']:.3f}", "Balance of precision and recall"),
                ("Precision", f"{results['Precision']:.3f}", "Correct when it predicts churn"),
                ("Recall", f"{results['Recall']:.3f}", "Share of churners it finds"),
                ("Accuracy", f"{results['Accuracy']:.3f}", "Share of all predictions correct"),
            ]))
    g1, g2 = st.columns(2, gap="large")
    with g1, st.container(border=True):
        st.html('<div class="section-title">Confusion matrix · test set</div>')
        cm = pd.DataFrame([
            {"Actual": "Stayed", "Predicted": "Stay", "Count": TN, "Label": "true negative", "Kind": "ok"},
            {"Actual": "Stayed", "Predicted": "Churn", "Count": FP, "Label": "false alarm", "Kind": "error"},
            {"Actual": "Left", "Predicted": "Stay", "Count": FN, "Label": "missed churner", "Kind": "error"},
            {"Actual": "Left", "Predicted": "Churn", "Count": TP, "Label": "churner found", "Kind": "ok"},
        ])
        axis = {"labelAngle": 0, "labelFontSize": 13, "labelColor": "#52525B", "titleColor": "#71717A",
                "titleFontWeight": 500, "domain": False, "ticks": False, "labelPadding": 8}
        st.vega_lite_chart(cm, {
            "height": 280,
            "config": {"view": {"stroke": None}},
            "resolve": {"scale": {"color": "independent"}},
            "encoding": {
                "x": {"field": "Predicted", "type": "nominal", "sort": ["Stay", "Churn"], "axis": axis},
                "y": {"field": "Actual", "type": "nominal", "sort": ["Stayed", "Left"], "axis": axis},
            },
            "layer": [
                {"mark": {"type": "rect", "cornerRadius": 10, "stroke": "#FFFFFF", "strokeWidth": 6},
                 "encoding": {"color": {"field": "Kind", "type": "nominal", "legend": None,
                                        "scale": {"domain": ["ok", "error"], "range": ["#EEF2FF", "#FEF2F2"]}}}},
                {"mark": {"type": "text", "fontSize": 30, "fontWeight": 600, "dy": -10},
                 "encoding": {"text": {"field": "Count"},
                              "color": {"field": "Kind", "type": "nominal", "legend": None,
                                        "scale": {"domain": ["ok", "error"], "range": ["#3730A3", "#B91C1C"]}}}},
                {"mark": {"type": "text", "fontSize": 12, "dy": 18, "color": "#71717A"},
                 "encoding": {"text": {"field": "Label"}}},
            ],
        }, width="stretch")
        st.caption(f"Found {TP} of {TP + FN} churners. {FP} false alarms among {TN + FP} customers who stayed.")
    with g2, st.container(border=True):
        st.html('<div class="section-title">Model selection · 5-fold cross-validated F1</div>')
        compare = pd.DataFrame({
            "Model": ["KNN (k = 5)", "Decision tree", "Logistic regression"],
            "CV F1": [0.809, 0.789, 0.691], "CV std": [0.020, 0.034, 0.070],
            "Test F1": [0.800, 0.811, 0.667], "Train F1": [0.873, 0.986, 0.733],
        })
        compare["Chosen"] = compare["Model"].eq("KNN (k = 5)").map({True: "yes", False: "no"})
        st.vega_lite_chart(compare, {
            "height": 170,
            "config": {"view": {"stroke": None}},
            "encoding": {
                "y": {"field": "Model", "type": "nominal", "sort": None,
                      "axis": {"title": None, "labelFontSize": 13, "labelColor": "#3F3F46", "labelLimit": 220,
                               "domain": False, "ticks": False, "labelPadding": 8}},
                "x": {"field": "CV F1", "type": "quantitative", "scale": {"domain": [0, 1]},
                      "axis": {"title": None, "grid": True, "gridColor": "#F4F4F5", "domain": False,
                               "ticks": False, "labelColor": "#A1A1AA", "format": ".1f"}},
            },
            "layer": [
                {"mark": {"type": "bar", "cornerRadiusEnd": 4, "height": 22},
                 "encoding": {"color": {"field": "Chosen", "type": "nominal", "legend": None,
                                        "scale": {"domain": ["yes", "no"], "range": ["#4F46E5", "#D4D4D8"]}}}},
                {"mark": {"type": "text", "align": "left", "dx": 6, "fontSize": 12, "fontWeight": 500,
                          "color": "#3F3F46"},
                 "encoding": {"text": {"field": "CV F1", "format": ".3f"}}},
            ],
        }, width="stretch")
        st.dataframe(compare.drop(columns="Chosen"), hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ["CV F1", "CV std", "Test F1", "Train F1"]})
        st.caption("The tree has a slightly higher test F1, but a lower CV F1 and it overfits "
                   "(train F1 0.986). KNN is the most stable model.")
    st.html('<div class="callout"><b>Why F1 and not accuracy?</b> Only 15.6% of customers leave. A model that '
            'always predicts “stay” gets 84.4% accuracy but finds no churners at all (F1 = 0).</div>')

# ======================================================================= tab 4
with tab_how:
    st.html('<div class="page-title">How it works</div><p class="page-sub">The whole model is one scikit-learn '
            'Pipeline, trained once by <code>train_model.py</code> and saved in <code>model.joblib</code>. '
            'The app only loads it.</p>')
    st.graphviz_chart("""
        digraph {
            rankdir=LR; bgcolor="transparent"; nodesep=0.3;
            node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#D4D4D8", penwidth=1.2,
                  fontname="Geist", fontsize=12, fontcolor="#09090B", margin="0.22,0.12"];
            edge [color="#A1A1AA", arrowsize=0.7];
            a [label="12 inputs\\nraw customer data"];
            b [label="make_features()\\n18 features"];
            c [label="StandardScaler\\n9 number features"];
            d [label="KNN, k = 5\\n5 most similar\\ntraining customers"];
            e [label="Majority vote\\n3+ of 5 left = churn", fillcolor="#18181B", color="#18181B", fontcolor="#FFFFFF"];
            a -> b -> c -> d -> e;
        }""", width="stretch")
    h1, h2, h3 = st.columns(3, gap="medium")
    with h1, st.container(border=True, height="stretch"):
        st.html('<div class="section-title">Engineered features</div>')
        st.markdown("""
- `failure_rate`: call failures ÷ calls
- `no_calls`: 1 if the customer made 0 calls
- `new_customer`: 1 if subscription ≤ 12 months
- `sms_log`: log(1 + SMS), because SMS is very skewed
- Age group as 4 dummy columns
""")
    with h2, st.container(border=True, height="stretch"):
        st.html('<div class="section-title">Training setup</div>')
        st.markdown("""
- 3,150 rows, 2,850 after removing duplicates
- 80 / 20 split, stratified, `random_state=42`
- StandardScaler fitted on the training set only
- Compared logistic regression, KNN and a decision tree
- Chosen by 5-fold cross-validated F1
""")
    with h3, st.container(border=True, height="stretch"):
        st.html('<div class="section-title">Limitations</div>')
        st.markdown("""
- Misses about 1 in 4 churners (21 of 89), mostly people who leave without complaining
- Data from one operator in one country
- KNN compares every new customer with all 2,280 training customers
""")

st.html('<div class="footer">Data: Iranian Churn Dataset, UCI Machine Learning Repository (CC BY 4.0) · '
        'Team 25: Islamkhan Yerzhigit, Mashirov Dizhan, Akhmetshiev Arman, Talgatbek Abilkhaiyr</div>')
