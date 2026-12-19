"""Customer Churn Predictor - Team 25 (Binary Brains), Intro to ML final exam.

Run on a laptop:  streamlit run app.py
The app only LOADS the saved model (model.joblib). It never trains the model again.
The look (colors, fonts) is set in .streamlit/config.toml and in style.css.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from churn_features import RAW_COLUMNS  # joblib needs this file to load the model

HERE = Path(__file__).parent
st.set_page_config(page_title="Relay · Customer churn prediction", page_icon=":material/insights:", layout="wide")

st.html(HERE / "style.css")


def badge(text, tone):
    return f'<span class="label-{tone}">{text}</span>'


def result_panel(prediction, votes, actual):
    verdict = "Likely to churn" if prediction else "Likely to stay"
    risk = "High" if votes >= 4 else "Medium" if votes >= 2 else "Low"
    segments = "".join('<i class="left"></i>' if i < votes else '<i></i>' for i in range(5))
    outcome = ""
    if actual is not None:
        answer = "Left" if actual else "Stayed"
        correct = actual == prediction
        outcome = (
            f'<div class="between truth"><span>Actual outcome · {answer}</span>'
            f'{badge("Correct", "green") if correct else badge("Incorrect", "red")}</div>'
        )
        if not correct:
            if actual:
                outcome += f"<p>The model missed {FN} of {TP + FN} customers who left.</p>"
            else:
                outcome += f"<p>The model flagged {FP} of {TN + FP} customers who stayed.</p>"
    return f"""
    <div class="result">
        <div class="verdict">{verdict}</div>
        <div class="between score"><span>{risk} risk</span><span>{votes}/5 left · {votes * 20}%</span></div>
        <div class="meter" aria-hidden="true">{segments}</div>
        <p>{votes} of the 5 nearest customers left. The model predicts churn when at least 3 leave.</p>
        {outcome}
    </div>
    """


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


def load_customer(row):
    for col in RAW_COLUMNS:
        value = test_rows.loc[row, col]
        st.session_state[col] = float(value) if col == "Customer Value" else int(value)
    st.session_state["loaded"] = {
        "row": int(row), "actual": int(test_rows.loc[row, "Churn"]),
        "values": tuple(st.session_state[c] for c in RAW_COLUMNS),
    }


def load_example():
    name = st.session_state["example"]
    if name is not None:
        load_customer(EXAMPLES[name])


def load_random():
    row = np.random.default_rng().choice(test_rows.index)
    st.session_state["example"] = None
    load_customer(row)


if "loaded" not in st.session_state:          # first visit: show example 1
    st.session_state["example"] = list(EXAMPLES)[0]
    load_example()

YES_NO = {0: "No", 1: "Yes"}
STATUS = {1: "Active", 2: "Non-active"}
TARIFF = {1: "Pay as you go", 2: "Contractual"}
AGE = {1: "Group 1 · about 15", 2: "Group 2 · about 25", 3: "Group 3 · about 30",
       4: "Group 4 · about 45", 5: "Group 5 · about 55"}

# The brand and tab bar share a row on wide screens.
st.html("""
<div class="mast">
    <div class="brand"><span aria-hidden="true" class="mark"><i></i><i></i><i></i><i></i></span>Relay</div>
    <div class="credit">Binary Brains <span>Team 25</span></div>
</div>
""")
tab_one, tab_many, tab_perf, tab_how = st.tabs(
    ["Predict", "Batch scoring", "Performance", "How it works"], key="navigation"
)

with tab_one:
    st.html("""
    <header class="landscape">
        <div class="headline" role="heading" aria-level="1">Customer churn prediction</div>
        <p>Predict whether a telecom customer will stay or leave based on their profile and usage.</p>
    </header>
    """)
    left, right = st.columns([1.55, 1], gap="large")

    with left, st.container(key="editor"):
        with st.container(key="chooser"):
            pick, rand = st.columns([1.65, 1], vertical_alignment="bottom")
            pick.selectbox("Example customer", list(EXAMPLES), key="example", on_change=load_example,
                           placeholder="Random test customer")
            rand.button("Random customer", icon=":material/shuffle:", on_click=load_random, width="stretch",
                        help="Load one of the 570 test customers at random.")

        current = tuple(st.session_state[c] for c in RAW_COLUMNS)
        loaded = st.session_state["loaded"]
        is_loaded = current == loaded["values"]
        source = f"Test customer #{loaded['row']}" if is_loaded else "Custom input"

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="profile"):
            st.markdown(":material/person_outline: **Profile**")
            st.segmented_control("Complaints", [0, 1], key="Complains", format_func=YES_NO.get,
                                 required=True, width="stretch", help="Did the customer make a complaint?")
            st.segmented_control("Status", [1, 2], key="Status", format_func=STATUS.get,
                                 required=True, width="stretch")
            st.segmented_control("Tariff plan", [1, 2], key="Tariff Plan", format_func=TARIFF.get,
                                 required=True, width="stretch")
            st.selectbox("Age group", [1, 2, 3, 4, 5], key="Age Group", format_func=AGE.get)
            st.slider("Subscription length (months)", 1, 60, key="Subscription Length")
            st.slider("Charge level", 0, 10, key="Charge Amount", help="0 is the lowest charge, 10 the highest.")
        with c2, st.container(key="usage"):
            st.markdown(":material/phone_in_talk: **Usage**  ·  First 9 months")
            st.number_input("Call failures", 0, 200, step=1, key="Call Failure")
            st.number_input("Calls", 0, 1000, step=1, key="Frequency of use")
            st.number_input("Call time (seconds)", 0, 100000, step=10, key="Seconds of Use")
            st.number_input("SMS sent", 0, 3000, step=1, key="Frequency of SMS")
            st.number_input("Distinct numbers called", 0, 500, step=1, key="Distinct Called Numbers")
            st.number_input("Customer value", 0.0, 10000.0, step=10.0, format="%.2f", key="Customer Value",
                            help="The operator’s customer value score, from 0 to 2,165 in the dataset.")

    with right:
        with st.container(key="receiver"):
            st.html(f'<div class="dial"><strong>Prediction</strong><span>{source}</span></div>')
            display = st.empty()
            if st.button("Predict churn", type="primary", icon=":material/arrow_forward:",
                         icon_position="right", width="stretch"):
                st.session_state["result_for"] = current

            has_result = st.session_state.get("result_for") == current
            if has_result:
                customer = pd.DataFrame([dict(zip(RAW_COLUMNS, current))])
                labels, counts = predict(customer)
                prediction, votes = int(labels[0]), int(counts[0])
                display.html(result_panel(prediction, votes, loaded["actual"] if is_loaded else None))
            else:
                display.html("""
                <div class="standby">
                    <div class="wave" aria-hidden="true"></div>
                    <div class="verdict">Ready to predict</div>
                    <p>Choose an example or enter customer details to estimate churn risk.</p>
                </div>
                """)

        if not has_result:
            st.html(f"""
            <section class="summary">
                <div class="between"><strong>Model overview</strong><span>KNN · k = 5</span></div>
                <dl>
                    <div><dt>Test accuracy</dt><dd>{results['Accuracy']:.1%}</dd></div>
                    <div><dt>F1 score</dt><dd>{results['F1']:.3f}</dd></div>
                    <div><dt>Churners detected</dt><dd>{TP} / {TP + FN}</dd></div>
                </dl>
                <p>Trained on {len(train_rows):,} customers and tested on {len(test_rows):,} from an Iranian telecom operator.</p>
            </section>
            """)
        else:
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
                f'<div class="row between"><span>{name}</span><span class="right">'
                f'<span class="meta num">{v}/5</span>'
                f'{badge("Churn", "red") if p == 1 else badge("Stay", "green")}'
                f'<span class="flip{"" if p != prediction else " none"}">{"Flips" if p != prediction else "Same"}</span>'
                f'</span></div>'
                for (name, _), p, v in zip(scenarios, p_if, v_if))
            st.html(f'<div class="list"><div class="head">What if the customer…</div>'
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
    use_sample = b2.toggle("Use sample data")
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
        styled = out.style.map(lambda v: "color:#AA381C;background-color:#FDE5D9;font-weight:500" if v == "Churn"
                               else "color:#17624F;background-color:#ECFDF5;font-weight:500", subset=["Prediction"])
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
        axis = {"labelAngle": 0, "labelFontSize": 13, "labelColor": "#445253", "titleColor": "#596666",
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
                                        "scale": {"domain": ["ok", "error"], "range": ["#DDE9DF", "#FDE5D9"]}}}},
                {"mark": {"type": "text", "fontSize": 30, "fontWeight": 600, "dy": -10},
                 "encoding": {"text": {"field": "Count"},
                              "color": {"field": "Kind", "type": "nominal", "legend": None,
                                        "scale": {"domain": ["ok", "error"], "range": ["#155744", "#AA381C"]}}}},
                {"mark": {"type": "text", "fontSize": 12, "dy": 18, "color": "#596666"},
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
                      "axis": {"title": None, "labelFontSize": 13, "labelColor": "#344449", "labelLimit": 220,
                               "domain": False, "ticks": False, "labelPadding": 8}},
                "x": {"field": "CV F1", "type": "quantitative", "scale": {"domain": [0, 1]},
                      "axis": {"title": None, "grid": True, "gridColor": "#E9E7E0", "domain": False,
                               "ticks": False, "labelColor": "#788787", "format": ".1f"}},
            },
            "layer": [
                {"mark": {"type": "bar", "cornerRadiusEnd": 4, "height": 22},
                 "encoding": {"color": {"field": "Chosen", "type": "nominal", "legend": None,
                                        "scale": {"domain": ["yes", "no"], "range": ["#D9491B", "#B5BFBD"]}}}},
                {"mark": {"type": "text", "align": "left", "dx": 6, "fontSize": 12, "fontWeight": 500,
                          "color": "#344449"},
                 "encoding": {"text": {"field": "CV F1", "format": ".3f"}}},
            ],
        }, width="stretch")
        st.dataframe(compare.drop(columns="Chosen"), hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in ["CV F1", "CV std", "Test F1", "Train F1"]})
        st.caption("The tree has a slightly higher test F1, but a lower CV F1 and it overfits "
                   "(train F1 0.986). KNN is the most stable model.")
    st.html('<div class="callout"><b>Why track F1?</b> Only 15.6% of customers leave. A model that '
            'always predicts “stay” gets 84.4% accuracy but finds no churners at all (F1 = 0).</div>')

# ======================================================================= tab 4
with tab_how:
    st.html('<div class="page-title">How it works</div><p class="page-sub">The model runs in a scikit-learn '
            'Pipeline, trained once by <code>train_model.py</code> and saved in <code>model.joblib</code>. '
            'Each prediction uses the saved model.</p>')
    st.html("""
    <ol class="pipeline" aria-label="Prediction steps">
        <li><strong>Customer profile</strong>12 input values</li>
        <li><strong>Feature engineering</strong>18 features</li>
        <li><strong>StandardScaler</strong>9 numeric features</li>
        <li><strong>KNN</strong>5 nearest customers</li>
        <li><strong>Majority vote</strong>3 or more left → churn</li>
    </ol>
    """)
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
