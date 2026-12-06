"""
Streamlit demo:  streamlit run app.py

Upload a CSV with date, description and amount columns (negative = money out),
or use the bundled sample statement.
"""
import os
import altair as alt
import joblib
import pandas as pd
import streamlit as st

import finance_core as fc

MODEL_PATH="models/classifier.joblib"
TRAIN_PATH="data/transactions.csv"
SAMPLE_PATH="data/sample_statement.csv"
CORRECTIONS_PATH="data/user_corrections.csv"
CORRECTION_WEIGHT=5          #a user's correction counts like 5 training examples

st.set_page_config(page_title="Where your money went", layout="wide", initial_sidebar_state="expanded")

#look and feel
INK, MUTED, LINE, PAPER="#1C2733", "#66727F", "#DDE3E0", "#F5F7F6"
TEAL, AMBER="#0F6B5F", "#B7791F"
CATEGORY_COLORS={
    "Housing": "#2F4B7C", "Groceries": "#59A14F", "Dining": "#F28E2B", "Transportation": "#EDC948", "Shopping": "#B07AA1", "Entertainment": "#FF9DA7", "Utilities": "#76B7B2",
    "Health": "#E15759", "Subscriptions": "#9C755F", "Travel": "#4E79A7", "Income": TEAL,
}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, h1, h2, h3,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], .stTabs button p, [data-testid="stMetricValue"] {{
  font-family: 'IBM Plex Sans', 'Segoe UI', Arial, sans-serif !important; }}
/* Streamlit draws its icons with a ligature font: keep it */
[data-testid="stIconMaterial"], span.material-symbols-rounded {{
  font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
.block-container, [data-testid="stMainBlockContainer"] {{ padding-top: 3rem;
  max-width: 1180px; margin-left: auto !important; margin-right: auto !important; }}
[data-testid="stSidebar"] {{ background: #EAF0ED; border-right: 1px solid {LINE}; }}
.stApp h1 {{ font-size: 2rem !important; font-weight: 600 !important; }}
.stApp h3 {{ font-size: 1.15rem !important; font-weight: 600 !important;
             letter-spacing: -0.005em; padding-top: 1.2rem !important; }}
.num {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
[data-testid="stMarkdownContainer"] p.source {{ color: {MUTED}; font-size: 0.9rem !important;
  margin: 0 0 0.4rem 0; }}
[data-testid="stMarkdownContainer"] p.hero {{ font-size: 2rem !important; line-height: 1.32 !important;
  font-weight: 400; max-width: 44rem; margin: 0 0 1.6rem 0; letter-spacing: -0.015em; }}
.strip {{ display: flex; height: 18px; border-radius: 4px; overflow: hidden; gap: 2px; }}
.strip div {{ height: 100%; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 0.35rem 1.4rem; margin: 0.7rem 0 0.2rem 0;
           font-size: 0.88rem; color: {MUTED}; }}
.legend span.dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px;
                    margin-right: 6px; vertical-align: 0; }}
.legend b {{ color: {INK}; font-weight: 500; }}
.review-note {{ margin: 1.2rem 0 0.4rem 0; padding: 0.6rem 0.9rem; border-left: 3px solid {AMBER};
                background: #FBF5EA; color: {INK}; font-size: 0.93rem; border-radius: 0 4px 4px 0; }}
.tips {{ margin: 0.2rem 0 1rem 0; }}
.tip {{ display: grid; grid-template-columns: 9.5rem 1fr; gap: 1rem; padding: 0.75rem 0;
        border-top: 1px solid {LINE}; font-size: 0.98rem; line-height: 1.5; max-width: 60rem; }}
.tip .kind {{ font-size: 0.85rem; font-weight: 600; padding-top: 0.1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; }}
.stTabs [aria-selected="true"] {{ color: {TEAL} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {TEAL}; }}
@media (max-width: 700px) {{
  [data-testid="stMarkdownContainer"] p.hero {{ font-size: 1.4rem !important; }}
  .tip {{ grid-template-columns: 1fr; gap: 0.2rem; }}
}}
</style>""", unsafe_allow_html=True)


def style_chart(chart, height):
    return (chart.properties(height=height, width="container").configure(font="IBM Plex Sans", background="transparent").configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, labelFontSize=12, grid=False, domainColor=LINE, tickColor=LINE).configure_axisX(grid=True, gridColor="#E6EBE8")
            .configure_legend(labelColor=INK, labelFontSize=12))

#Dollar amount for HTML; &#36; keeps Streamlit from reading $ as LaTeX."""
def money(x):
    return f"&#36;{x:,.0f}"


def html(text):
    st.markdown(text, unsafe_allow_html=True)


#model loading
def train_model(extra=None):
    train=fc.prepare(pd.read_csv(TRAIN_PATH))
    if extra is not None and len(extra):
        extra=fc.prepare(extra[["date", "description", "amount", "category"]])
        train=pd.concat([train]+[extra]*CORRECTION_WEIGHT, ignore_index=True)
    return fc.build_model("hybrid").fit(train, train["category"])


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        bundle=joblib.load(MODEL_PATH)
        return bundle["model"], bundle["name"]
    return train_model(), fc.MODEL_NAMES["hybrid"]


def load_corrections():
    if os.path.exists(CORRECTIONS_PATH):
        return pd.read_csv(CORRECTIONS_PATH)
    return pd.DataFrame(columns=["date", "description", "amount", "category"])


if "model" not in st.session_state:
    st.session_state.model, st.session_state.model_name=load_model()
model=st.session_state.model

#sidebar
with st.sidebar:
    st.header("Statement")
    uploaded=st.file_uploader("Upload a CSV", type="csv", help="Needs date, description and amount columns. " "Spending should be negative, income positive.")
    use_sample=st.checkbox("Use the sample statement", value=uploaded is None, help="A year of simulated transactions, including merchants the model never saw.")
    threshold=st.slider("Ask me to check a transaction below this confidence", 0.3, 0.95, 0.6, 0.05)
    st.caption(f"Model: {st.session_state.model_name}")

if uploaded is not None and not use_sample:
    raw=pd.read_csv(uploaded)
    source=uploaded.name
elif use_sample:
    raw=pd.read_csv(SAMPLE_PATH)
    source="sample statement"
else:
    st.title("Where your money went")
    st.write("Upload a bank statement CSV in the sidebar, or tick " "“Use the sample statement” to try it out.")
    st.stop()

try:
    df=fc.prepare(raw)
except ValueError as e:
    st.error(str(e))
    st.stop()
if df["amount"].ge(0).all():
    st.warning("All amounts are positive, so everything is treated as spending. " "If your bank lists income too, make spending negative.")
    df["amount"]=-df["amount"]
    df["is_credit"]=0

#categorise
result=fc.predict_with_confidence(model, df, threshold)

#remembered corrections override the model for the same merchant
memory=load_corrections()
if len(memory):
    remembered=dict(zip(memory["description"].map(fc.clean_description).map(fc.merchant_key), memory["category"]))
    keys=result["clean"].map(fc.merchant_key)
    hit=keys.isin(remembered)
    result.loc[hit, "category"]=keys[hit].map(remembered)
    result.loc[hit, "confidence"]=1.0
    result.loc[hit, "uncertain"]=False

spending=result[result["amount"]<0]
income=result.loc[result["amount"]>0, "amount"].sum()
total_spend=spending["amount"].abs().sum()
n_months=max(result["month"].nunique(), 1)

first, last=result["date"].min(), result["date"].max()
per_month_spend, per_month_income=total_spend/n_months, income/n_months
html(f'<p class="source">{len(result):,} transactions from {source}, 'f'{first:%b %Y} to {last:%b %Y}</p>')
if income>0:
    kept=(income-total_spend)/income
    verdict=(f"you kept <span class='num'>{kept:.0%}</span> of what you earned"
               if kept>=0 else
               f"you spent <span class='num'>{-kept:.0%}</span> more than you earned")
    html(f'<p class="hero">You spent <span class="num">{money(per_month_spend)}</span> a month and earned <span class="num">{money(per_month_income)}</span>, so {verdict}.</p>')
else:
    html(f'<p class="hero">You spent <span class="num">{money(per_month_spend)}</span> a month.</p>')

#where each dollar went: one full-width strip
share=spending.assign(spend=spending["amount"].abs()).groupby("category")["spend"].sum().sort_values(ascending=False)
segments="".join(
    f'<div style="width:{v/share.sum()*100:.2f}%;background:{CATEGORY_COLORS.get(c, MUTED)}" title="{c}: {v/share.sum():.0%}"></div>' for c, v in share.items())
legend="".join(
    f'<span><span class="dot" style="background:{CATEGORY_COLORS.get(c, MUTED)}"></span><b>{c}</b> {money(v/n_months)}/mo, {v / share.sum():.0%}</span>'
    for c, v in share.items())
html(f'<div class="strip">{segments}</div><div class="legend">{legend}</div>')

n_review=int(result["uncertain"].sum())
if n_review:
    html(f'<div class="review-note"><span class="num">{n_review}</span> transactions are below {threshold:.0%} confidence. Check them in the Review tab so your totals stay accurate.</div>')

tab_overview, tab_review, tab_all, tab_try, tab_model=st.tabs(["Insights", "Review", "All transactions", "Try a description", "How well it works"])

#overview
with tab_overview:
    st.subheader("What you could change")
    rows=[]
    for tip in fc.saving_tips(result):
        if "recurring" in tip:
            kind, color="Recurring charges", TEAL
        elif "unusual month" in tip:
            kind, color="Unusual month", AMBER
        elif "unusual purchase" in tip:
            kind, color="Large purchase", AMBER
        elif "savings rate" in tip:
            kind, color="Savings rate", TEAL
        else:
            kind, color="Biggest expense", TEAL
        rows.append(f'<div class="tip"><div class="kind" style="color:{color}">{kind}</div><div>{tip.replace("$", "&#36;")}</div></div>')
    html(f'<div class="tips">{"".join(rows)}</div>')

    by_cat=(share/n_months).rename("spend").reset_index()
    mm=fc.monthly_matrix(result)
    monthly=mm.reset_index().melt(id_vars="month", var_name="category", value_name="spend")
    monthly["label"]=monthly["month"].dt.strftime("%b %y")
    monthly=monthly.drop(columns="month")      #Altair cannot serialise Period values
    monthly=monthly[monthly["spend"]>0]
    month_order=[p.strftime("%b %y") for p in mm.index]
    present=[c for c in CATEGORY_COLORS if c in set(share.index)]
    colors=alt.Scale(domain=present, range=[CATEGORY_COLORS[c] for c in present])
    cat_order=list(by_cat.sort_values("spend", ascending=False)["category"])

    left, right=st.columns([5, 6], gap="large")
    with left:
        st.subheader("Average month")
        bars=alt.Chart(by_cat).encode(
            y=alt.Y("category:N", sort=cat_order, title=None),
            x=alt.X("spend:Q", title=None, axis=alt.Axis(format="$,.0f", tickCount=4), scale=alt.Scale(domain=[0, by_cat["spend"].max() * 1.2])),
            tooltip=[alt.Tooltip("category:N", title="Category"), alt.Tooltip("spend:Q", title="Per month", format="$,.0f")])
        chart=(bars.mark_bar(cornerRadiusEnd=3, size=16).encode( color=alt.Color("category:N", scale=colors, legend=None))
                +bars.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(text=alt.Text("spend:Q", format="$,.0f")))
        st.altair_chart(style_chart(chart, height=34*len(by_cat)+20))
    with right:
        st.subheader("Month by month")
        chart=alt.Chart(monthly).mark_bar().encode(
            x=alt.X("label:N", sort=month_order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sum(spend):Q", title=None, axis=alt.Axis(format="$,.0f", tickCount=5)),
            color=alt.Color("category:N", scale=colors, title=None, legend=alt.Legend(orient="bottom", columns=4, symbolType="square")),
            order=alt.Order("category:N"),
            tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("category:N", title="Category"), alt.Tooltip("spend:Q", title="Spent", format="$,.0f")])
        st.altair_chart(style_chart(chart, height=330))

    unusual=fc.find_unusual_months(result)
    rec=fc.find_recurring(result)
    money_col=st.column_config.NumberColumn(format="dollar")
    rec=rec.assign(merchant=rec["merchant"].str.title())
    left, right=st.columns([5, 6], gap="large")
    with left:
        st.subheader("Charges that repeat every month")
        st.dataframe(rec.rename(columns={"merchant": "Merchant", "category": "Category", "months": "Months seen", "monthly_cost": "Per month"}), hide_index=True, width="stretch",
                     column_config={"Per month": money_col})
    with right:
        st.subheader("Months that stood out")
        if len(unusual):
            st.dataframe(unusual.rename(columns={"month": "Month", "category": "Category", "spend": "Spent", "typical": "Typical month"}), hide_index=True, width="stretch",
                         column_config={"Spent": money_col, "Typical month": money_col})
            st.caption("Found with an Isolation Forest over each month's spending by category.")
        else:
            st.write("No month stood out from your usual pattern.")

#review loop
with tab_review:
    todo=result[result["uncertain"]].sort_values("confidence")
    if todo.empty:
        st.success("Every transaction is above the confidence threshold.")
    else:
        st.write(f"{len(todo)} transactions fell below {threshold:.0%} confidence. ""Fix any that are wrong, then save. Corrections apply to every transaction from the same merchant, and retraining teaches the model.")
        edit=todo[["date", "description", "amount", "category", "second_guess", "confidence"]].copy()
        edit["date"]=edit["date"].dt.date
        edited=st.data_editor(edit, hide_index=True, width="stretch", disabled=["date", "description", "amount", "second_guess", "confidence"],
            column_config={
                "category": st.column_config.SelectboxColumn("Category", options=fc.CATEGORIES),
                "second_guess": "Model's second guess",
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1),
            })
        b1, b2=st.columns(2)
        if b1.button("Save corrections", type="primary"):
            changed=edited[edited["category"]!=edit["category"]]
            if changed.empty:
                st.info("Nothing changed. Pick a different category for any row that is wrong.")
            else:
                new=changed[["date", "description", "amount", "category"]]
                pd.concat([load_corrections(), new]).drop_duplicates("description", keep="last").to_csv(CORRECTIONS_PATH, index=False)
                st.rerun()
        if b2.button("Retrain the model with my corrections"):
            with st.spinner("Retraining…"):
                st.session_state.model=train_model(load_corrections())
                st.session_state.model_name=fc.MODEL_NAMES["hybrid"]+"+your corrections"
            st.rerun()
    if len(memory):
        with st.expander(f"Your saved corrections ({len(memory)})"):
            st.dataframe(memory, hide_index=True, width="stretch")
            if st.button("Forget all corrections"):
                os.remove(CORRECTIONS_PATH)
                st.session_state.model, st.session_state.model_name=load_model()
                st.rerun()

#all rows
with tab_all:
    pick=st.multiselect("Show categories", fc.CATEGORIES, default=fc.CATEGORIES)
    view=result[result["category"].isin(pick)][["date", "description", "amount", "category", "confidence"]]
    st.dataframe(view.assign(date=view["date"].dt.date), hide_index=True,
                 width="stretch",
                 column_config={"confidence": st.column_config.ProgressColumn(
                     "Confidence", min_value=0, max_value=1)})
    st.download_button("Download categorized CSV", view.to_csv(index=False).encode(), "categorized_transactions.csv", "text/csv")

#single example
with tab_try:
    text=st.text_input("Type a transaction description", "SQ *RAMEN NAKAMURA #221 SAN JOSE CA")
    amount=st.number_input("Amount (negative for spending)", value=-18.50)
    if text:
        one=fc.prepare(pd.DataFrame({"date": [pd.Timestamp.today()], "description": [text], "amount": [amount]}))
        proba=pd.Series(model.predict_proba(one)[0], index=model.classes_)\
            .sort_values(ascending=False)
        st.write(f"Cleaned text: `{one['clean'][0]}`")
        st.write(f"Prediction: **{proba.index[0]}** ({proba.iloc[0]:.0%} confident)")
        st.bar_chart(proba.head(5), horizontal=True, x_label="Probability", y_label="")

#evaluation
with tab_model:
    if os.path.exists("results/model_comparison.csv"):
        st.write("5-fold cross-validation on the labeled training set. ""“Unseen merchant” means every test merchant was absent from training.")
        st.dataframe(pd.read_csv("results/model_comparison.csv"), hide_index=True, width="stretch")
        cols=st.columns(2)
        for i, f in enumerate(["fig_model_comparison.png", "fig_confusion_matrix.png", "fig_confidence_threshold.png", "fig_learning_curve.png"]):
            path=os.path.join("results", f)
            if os.path.exists(path):
                cols[i % 2].image(path)
    else:
        st.write("Run `python train_evaluate.py` to produce the evaluation results.")
