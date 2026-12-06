"""
Shared building blocks used by train_evaluate.py and app.py.

1. clean_description  - normalise noisy bank-statement text
2. KeywordClassifier  - rule-based baseline (what a hand-written tracker does)
3. build_model        - supervised text classifiers (Naive Bayes, LogReg, SVM)
4. insights           - monthly summaries, recurring charges, anomalies, tips
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

CATEGORIES=["Groceries", "Dining", "Transportation", "Shopping", "Entertainment", "Utilities", "Health", "Subscriptions", "Travel", "Housing", "Income"]

#1. Text cleaning
_PREFIX=re.compile(
    r"^(sq \*|tst\* ?|sp \* ?|pos |debit card purchase |paypal \*|checkcard \d+ |"
    r"purchase authorized on \d{2}/\d{2} |ach credit |direct dep )+")
_PHONE=re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
_STATE=re.compile(r"\b(ca|ma|wa|ny|tx|or|nv|az|il|fl)$")


def clean_description(text: str)->str:
    t=str(text).lower().strip()
    t=_PREFIX.sub("", t)
    t=_PHONE.sub(" ", t)
    t=re.sub(r"ppd id:? ?\d+", " ", t)
    t=re.sub(r"#\s?\d+", " ", t)             #store numbers
    t=re.sub(r"\b\d{4,}\b", " ", t)          #long reference numbers
    t=re.sub(r"[^a-z0-9&.\s]", " ", t)       #keep letters, digits, & and .
    t=re.sub(r"\s+", " ", t).strip()
    t=_STATE.sub("", t).strip()              #trailing state code
    return t


def merchant_key(clean_text: str)->str:
    """Rough merchant identity: first two tokens of the cleaned text."""
    return " ".join(clean_text.split()[:2])


def prepare(df: pd.DataFrame)->pd.DataFrame:
    """Standardise a user CSV into date/description/amount columns."""
    df=df.copy()
    df.columns=[c.strip().lower() for c in df.columns]
    rename={}
    for c in df.columns:
        if c in ("date", "transaction date", "posted date", "posting date"):
            rename[c]="date"
        elif c in ("description", "transaction description", "details", "transaction details", "memo", "name"):
            rename[c]="description"
        elif c in ("amount", "transaction amount", "value"):
            rename[c]="amount"
    df=df.rename(columns=rename)
    missing={"date", "description", "amount"}-set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s): {', '.join(sorted(missing))}. "
                         "Expected date, description and amount.")
    df["date"]=pd.to_datetime(df["date"], errors="coerce")
    df["amount"]=pd.to_numeric(df["amount"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    df =df.dropna(subset=["date", "amount"]).reset_index(drop=True)
    df["description"]=df["description"].fillna("").astype(str)
    df["clean"]=df["description"].map(clean_description)
    df["log_amount"]=np.log1p(df["amount"].abs())
    df["is_credit"]=(df["amount"] > 0).astype(int)   #money coming in
    df["weekday"]=df["date"].dt.dayofweek
    df["month"]=df["date"].dt.to_period("M")
    return df


#2. Keyword baseline
KEYWORDS = {
    "Groceries": ["grocery", "market", "foods", "safeway", "trader joe", "kroger", "aldi", "supermarket", "costco whse", "instacart"],
    "Dining": ["restaurant", "cafe", "coffee", "pizza", "burger", "starbucks", "mcdonald", "chipotle", "doordash", "uber eats", "taco", "sushi", "bbq"],
    "Transportation": ["uber", "lyft", "shell", "chevron", "gas", "parking", "transit", "clipper", "toll", "bart", "caltrain"],
    "Shopping": ["amazon", "target", "walmart", "best buy", "ikea", "store", "nike", "macy", "etsy", "home depot"],
    "Entertainment": ["theatre", "cinema", "ticket", "steam", "playstation", "games", "museum", "bowl"],
    "Utilities": ["pg&e", "electric", "water", "comcast", "xfinity", "at&t", "verizon", "t-mobile", "wireless", "internet", "energy"],
    "Health": ["pharmacy", "cvs", "walgreens", "fitness", "health", "dental", "clinic", "medical", "kaiser"],
    "Subscriptions": ["netflix", "spotify", "hulu", "disney", "prime", "premium", "apple.com", "subscription", "membership"],
    "Travel": ["airlines", "air lines", "hotel", "airbnb", "expedia", "marriott", "hilton", "booking", "rental"],
    "Housing": ["rent", "apartment", "apts", "property", "mortgage", "hoa"],
    "Income": ["payroll", "dir dep", "direct dep", "deposit", "salary", "refund"],
}


class KeywordClassifier(BaseEstimator, ClassifierMixin):
    """First keyword hit wins, in the dictionary order above; else 'Shopping'. This mimics the hand-written rules in a typical budgeting script and is deliberately left un-tuned: it is the reference point the ML models must beat.
    """

    def __init__(self, default="Shopping"):
        self.default=default

    def fit(self, X, y=None):
        self.classes_=np.array(CATEGORIES)
        return self

    def _one(self, text):
        for cat, words in KEYWORDS.items():
            if any(w in text for w in words):
                return cat
        return self.default

    def predict(self, X):
        texts=X["clean"] if isinstance(X, pd.DataFrame) else X
        return np.array([self._one(t) for t in texts])


#3. Supervised models
def keyword_hits(X):
    """Multi-hot vector: which categories' keywords appear in the text. Used as features by the hybrid model, so the classifier *learns* how much to trust each rule
    instead of applying them in a fixed order.
    """
    texts=X["clean"] if isinstance(X, pd.DataFrame) else X
    return np.array([[any(w in t for w in words) for words in KEYWORDS.values()]
                     for t in texts], dtype=float)


class SentenceEmbeddings(BaseEstimator):
    """Pretrained sentence embeddings (Sentence-BERT, all-MiniLM-L6-v2).
    Optional: needs `pip install sentence-transformers` and an internet connection the first time (about 90 MB download). Embeddings carry general world knowledge,
    e.g. that an unseen 'ramen' shop is a restaurant.
    """

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name=model_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from sentence_transformers import SentenceTransformer
        if not hasattr(self, "_encoder"):
            self._encoder=SentenceTransformer(self.model_name)
            self._cache={}
        texts=list(X["clean"] if isinstance(X, pd.DataFrame) else X)
        new=[t for t in set(texts) if t not in self._cache]
        if new:
            for t, v in zip(new, self._encoder.encode(new, normalize_embeddings=True, batch_size=128)):
                self._cache[t]=v
        return np.vstack([self._cache[t] for t in texts])

    def __getstate__(self):                 #do not pickle the encoder itself
        state=self.__dict__.copy()
        state.pop("_encoder", None)
        state.pop("_cache", None)
        return state


def embeddings_available():
    try:
        import sentence_transformers  #noqa: F401
        return True
    except ImportError:
        return False


def _amount_bins():
    """Ten quantile bins of log(amount), one-hot encoded. `quantile_method` only exists in scikit-learn>=1.7, so fall back on older versions.
    """
    try:
        return KBinsDiscretizer(n_bins=10, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf")
    except TypeError:
        return KBinsDiscretizer(n_bins=10, encode="onehot", strategy="quantile")


def _features(word=True, char=True, numeric=True, keywords=False, embeddings=False):
    parts=[]
    if word:
        parts.append(("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True), "clean"))
    if char:
        #character n-grams survive abbreviations, typos and truncation
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), "clean"))
    if numeric:
        parts.append(("amount", _amount_bins(), ["log_amount"]))
        parts.append(("flags", OneHotEncoder(handle_unknown="ignore"),
                      ["is_credit", "weekday"]))
    if keywords:
        parts.append(("keywords", FunctionTransformer(keyword_hits), ["clean"]))
    if embeddings:
        parts.append(("embed", SentenceEmbeddings(), ["clean"]))
    return ColumnTransformer(parts)


def build_model(name: str, word=True, char=True, numeric=True)->Pipeline:
    if name=="keyword":
        return Pipeline([("clf", KeywordClassifier())])
    keywords=name in ("hybrid", "embed_hybrid")
    embeddings=name=="embed_hybrid"
    if name=="naive_bayes":
        clf=ComplementNB(alpha=0.3)        #Complement NB copes with class imbalance
    elif name=="logreg":
        clf=LogisticRegression(C=1, max_iter=3000, class_weight="balanced")
    elif name in ("hybrid", "embed_hybrid"):
        clf=LogisticRegression(C=1, max_iter=3000, class_weight="balanced")
    elif name=="svm":
        #calibration turns SVM margins into probabilities for the confidence flag
        clf = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), method="sigmoid", cv=3)
    else:
        raise ValueError(name)
    return Pipeline([("features", _features(word, char, numeric, keywords, embeddings)), ("clf", clf)])


MODEL_NAMES={"keyword": "Keyword rules (baseline)", "naive_bayes": "Complement Naive Bayes", "logreg": "Logistic Regression", "svm": "Linear SVM (calibrated)", "hybrid": "Hybrid: LogReg + rule features"}
if embeddings_available():
    MODEL_NAMES["embed_hybrid"]="Hybrid + sentence embeddings"


def predict_with_confidence(model, df, threshold=0.6):
    proba=model.predict_proba(df)
    classes=model.classes_
    order=np.argsort(-proba, axis=1)
    out=df.copy()
    out["category"]=classes[order[:, 0]]
    out["confidence"]=proba[np.arange(len(df)), order[:, 0]]
    out["second_guess"]=classes[order[:, 1]]
    out["uncertain"]=out["confidence"]<threshold
    return out


#4. Spending insights
def find_recurring(df: pd.DataFrame, min_months=3, max_cv=0.1):
    """Charges from the same merchant, in most months, at a near-constant amount."""
    exp=df[df["amount"]<0].copy()
    exp["key"]=exp["clean"].map(merchant_key)
    rows=[]
    for key, g in exp.groupby("key"):
        months=g["month"].nunique()
        amt=g["amount"].abs()
        if months>=min_months and amt.std(ddof=0)/amt.mean()<=max_cv:
            rows.append({"merchant": key, "category": g["category"].mode()[0], "months": months, "monthly_cost": round(amt.mean(), 2)})
    return pd.DataFrame(rows, columns=["merchant", "category", "months", "monthly_cost"])\
        .sort_values("monthly_cost", ascending=False)


def monthly_matrix(df):
    exp=df[df["category"] != "Income"]
    return exp.assign(spend=exp["amount"].abs())\
        .pivot_table(index="month", columns="category", values="spend", aggfunc="sum", fill_value=0)


def find_unusual_months(df, contamination=0.15):
    """Isolation Forest over each month's category-spending vector. Returns the flagged months and, for each, the category that rose most above its own median month.
    """
    m=monthly_matrix(df)
    if len(m)<6:
        return pd.DataFrame(columns=["month", "category", "spend", "typical"])
    X=np.log1p(m.values)
    iso=IsolationForest(n_estimators=300, contamination=contamination, random_state=0)
    flags=iso.fit_predict(X)==-1
    med=m.median()
    rows=[]
    for month in m.index[flags]:
        excess=m.loc[month]-med
        cat=excess.idxmax()
        if excess[cat]>0:
            rows.append({"month": str(month), "category": cat, "spend": round(m.loc[month, cat], 2), "typical": round(med[cat], 2)})
    return pd.DataFrame(rows)


def find_large_purchases(df, z=3.5):
    """Single transactions far above that category's usual amount (robust z-score)."""
    exp=df[(df["amount"]<0)&(df["category"]!="Housing")].copy()
    exp["abs"]=exp["amount"].abs()
    out=[]
    for cat, g in exp.groupby("category"):
        if len(g)<8:
            continue
        med=g["abs"].median()
        mad=(g["abs"]-med).abs().median() or 1.0
        score=0.6745*(g["abs"]-med)/mad
        out.append(g[score>z])
    if not out:
        return exp.iloc[0:0]
    return pd.concat(out).sort_values("abs", ascending=False)


def saving_tips(df: pd.DataFrame):
    tips=[]
    exp=df[df["amount"]<0]
    income=df.loc[df["amount"]>0, "amount"].sum()
    spend=exp["amount"].abs().sum()
    n_months=max(df["month"].nunique(), 1)

    by_cat=exp.groupby("category")["amount"].sum().abs().sort_values(ascending=False)
    flexible=by_cat.drop(["Housing", "Utilities"], errors="ignore")
    if len(flexible):
        top, share=flexible.index[0], flexible.iloc[0] / spend
        tips.append(f"{top} is your largest flexible expense at ${flexible.iloc[0]/n_months:,.0f} per month  ({share:.0%} of spending). Cutting it by 15% would save about "
                    f"${0.15*flexible.iloc[0]/n_months:,.0f} a month.")

    rec=find_recurring(df)
    subs=rec[rec["category"].isin(["Subscriptions", "Entertainment", "Health"])]
    if len(subs):
        tips.append(f"You have {len(subs)} recurring charges such as {', '.join(subs['merchant'].head(3))}, totalling ${subs['monthly_cost'].sum():,.0f} a month "
                    f"(${12 * subs['monthly_cost'].sum():,.0f} a year). Check which ones you still use.")

    for _, r in find_unusual_months(df).iterrows():
        tips.append(f"{r['month']} was an unusual month: {r['category']} spending reached ${r['spend']:,.0f} versus a typical ${r['typical']:,.0f}.")

    big=find_large_purchases(df)
    if len(big):
        b=big.iloc[0]
        tips.append(f"Your largest unusual purchase was ${b['abs']:,.0f} at {b['description']} on {b['date']:%b %d}. For one-off purchases like this, a 48-hour waiting rule can help.")

    if income>0:
        rate=(income-spend)/income
        if rate<0.2:
            tips.append(f"Your savings rate is {rate:.0%}. A common target is 20%, which would mean spending ${(spend-0.8*income)/n_months:,.0f} less per month.")
        else:
            tips.append(f"Your savings rate is {rate:.0%}, above the common 20% target.")
    return tips


#Quick self-test:  python finance_core.py
if __name__=="__main__":
    import warnings
    from sklearn.model_selection import train_test_split
    warnings.filterwarnings("ignore")

    print("1. Text cleaning")
    for raw in ["SQ *PHILZ COFFEE #4821 SAN JOSE CA", "PURCHASE AUTHORIZED ON 03/14 CHEVRON", "NETFLIX.COM 866-579-7172 CA", "DIRECT DEP ACME CORP PAYROLL PPD ID: 4821733"]:
        print(f"   {raw:45s}->{clean_description(raw)}")

    data=prepare(pd.read_csv("data/transactions.csv"))
    train, test=train_test_split(data, test_size=0.2, random_state=0, stratify=data["category"])

    print("\n2. Accuracy on a random 80/20 split")
    for name in ["keyword", "logreg", "hybrid"]:
        model=build_model(name).fit(train, train["category"])
        acc=(model.predict(test)==test["category"]).mean()
        print(f"   {MODEL_NAMES[name]:32s} {acc:.3f}")

    print("\n3. Hybrid model on new descriptions (top guess and confidence)")
    examples=pd.DataFrame({
        "date": ["2025-03-01"]*4,
        "description": ["RAMEN NAKAMURA SAN JOSE CA", "RENT PAYMENT ZELLE", "TARGET #1203", "TARGET #1203"],
        "amount": [-18.5, -2400, -22.0, -180.0]})
    shown=predict_with_confidence(model, prepare(examples))
    for _, r in shown.iterrows():
        print(f"   {r['description']:28s} ${abs(r['amount']):>7,.2f} -> {r['category']:14s} {r['confidence']:.2f} {'  (needs review)' if r['uncertain'] else ''}")
