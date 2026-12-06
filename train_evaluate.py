"""
Train and evaluate transaction classifiers.

Two evaluation settings (5-fold cross-validation each):
  random   - stratified folds; the same merchant can be in train and test
  merchant - StratifiedGroupKFold grouped by merchant; every test merchant is
             unseen, which is the realistic case for a new user

Outputs go to results/ (tables + figures for the report) and the final model
is saved to models/classifier.joblib.
"""
import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

from finance_core import (CATEGORIES, MODEL_NAMES, build_model, prepare)

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})


def folds(kind, df, y, k=5):
    if kind=="random":
        return StratifiedKFold(k, shuffle=True, random_state=0).split(df, y)
    return StratifiedGroupKFold(k, shuffle=True, random_state=0).split(df, y, df["merchant"])


def cross_validate(make_model, df, y, kind):
    """Returns per-fold scores plus out-of-fold predictions and probabilities."""
    pred=np.empty(len(df), dtype=object)
    proba=np.zeros((len(df), len(CATEGORIES)))
    accs, f1s, secs=[], [], []
    for tr, te in folds(kind, df, y):
        model=make_model()
        t0=time.time()
        model.fit(df.iloc[tr], y[tr])
        secs.append(time.time()-t0)
        p=model.predict(df.iloc[te])
        pred[te]=p
        if hasattr(model, "predict_proba"):
            pr=model.predict_proba(df.iloc[te])
            cols=[list(model.classes_).index(c) if c in model.classes_ else None
                    for c in CATEGORIES]
            for j, c in enumerate(cols):
                if c is not None:
                    proba[te, j]=pr[:, c]
        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p, average="macro"))
    return dict(acc=np.mean(accs), acc_sd=np.std(accs), f1=np.mean(f1s), f1_sd=np.std(f1s), fit_sec=np.mean(secs), pred=pred, proba=proba)


#The sentence-embedding model is slow (downloads ~90 MB and encodes every description), so it only runs when asked:  python train_evaluate.py --embeddings
MODELS=[m for m in MODEL_NAMES if m!="embed_hybrid" or "--embeddings" in sys.argv]


def main():
    df=prepare(pd.read_csv("data/transactions.csv"))
    df["merchant"]=pd.read_csv("data/transactions.csv")["merchant"]
    #plain numpy array: pandas 3+pyarrow would otherwise give an Arrow string array, which scikit-learn's calibrated SVM cannot index
    y=np.asarray(df["category"], dtype=object)
    print(f"{len(df)} transactions, {df['merchant'].nunique()} merchants, {len(CATEGORIES)} categories\n")

    #1. Model comparison
    rows, oof=[], {}
    for name in MODELS:
        for kind in ("random", "merchant"):
            r=cross_validate(lambda: build_model(name), df, y, kind)
            oof[(name, kind)]=r
            rows.append({"model": MODEL_NAMES[name], "split": kind, "accuracy": r["acc"], "accuracy_sd": r["acc_sd"], "macro_f1": r["f1"], "macro_f1_sd": r["f1_sd"],
                         "train_seconds": r["fit_sec"]})
            print(f"{MODEL_NAMES[name]:28s} {kind:9s} acc={r['acc']:.3f} macroF1={r['f1']:.3f}±{r['f1_sd']:.3f}")
    comp=pd.DataFrame(rows)
    comp.round(4).to_csv("results/model_comparison.csv", index=False)

    fig, ax=plt.subplots(figsize=(6.5, 3.2))
    piv=comp.pivot(index="model", columns="split", values="macro_f1")\
        .loc[[MODEL_NAMES[m] for m in MODELS]]
    err=comp.pivot(index="model", columns="split", values="macro_f1_sd")\
        .loc[[MODEL_NAMES[m] for m in MODELS]]
    piv[["random", "merchant"]].plot.bar(ax=ax, yerr=err[["random", "merchant"]], capsize=3, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Macro-F1 (5-fold CV)")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.legend(["Random split", "Unseen-merchant split"], loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig("results/fig_model_comparison.png")
    plt.close(fig)

    #pick the best ML model on the harder split
    ml=comp[(comp["split"]=="merchant")&(comp["model"]!=MODEL_NAMES["keyword"])]
    best_label=ml.sort_values("macro_f1").iloc[-1]["model"]
    best=[k for k, v in MODEL_NAMES.items() if v==best_label][0]
    print(f"\nBest model on unseen merchants: {best_label}")

    #2. Feature ablation
    #(ablation uses the plain feature switches; rule features stay on for hybrids)
    ablations=[("Word TF-IDF only", dict(word=True, char=False, numeric=False)), ("Char n-grams only", dict(word=False, char=True, numeric=False)),
                 ("Word+char", dict(word=True, char=True, numeric=False)), ("Word+char+amount/date", dict(word=True, char=True, numeric=True))]
    ab_rows=[]
    for label, kw in ablations:
        r=cross_validate(lambda: build_model(best, **kw), df, y, "merchant")
        ab_rows.append({"features": label, "macro_f1": r["f1"], "macro_f1_sd": r["f1_sd"], "accuracy": r["acc"]})
        print(f"  ablation {label:28s} macroF1={r['f1']:.3f}")
    pd.DataFrame(ab_rows).round(4).to_csv("results/feature_ablation.csv", index=False)

    #3. Confusion matrix+per-class report
    r=oof[(best, "merchant")]
    cm=confusion_matrix(y, r["pred"], labels=CATEGORIES, normalize="true")
    fig, ax=plt.subplots(figsize=(6.2, 5.2))
    im=ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=60, ha="right")
    ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            if cm[i, j]>=0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{best_label}, unseen-merchant split (row-normalised)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig("results/fig_confusion_matrix.png")
    plt.close(fig)

    report=classification_report(y, r["pred"], labels=CATEGORIES, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(3).to_csv("results/per_class_report.csv")
    kw=oof[("keyword", "merchant")]
    kw_report=classification_report(y, kw["pred"], labels=CATEGORIES, output_dict=True, zero_division=0)
    per_class=pd.DataFrame({"keyword_f1": {c: kw_report[c]["f1-score"] for c in CATEGORIES}, f"{best}_f1": {c: report[c]["f1-score"] for c in CATEGORIES}})
    per_class.round(3).to_csv("results/per_class_f1_vs_keyword.csv")

    #4. Confidence threshold (handling ambiguity)
    conf=r["proba"].max(axis=1)
    correct=r["pred"]==y
    thr_rows=[]
    for t in np.arange(0.0, 0.96, 0.05):
        keep=conf>=t
        thr_rows.append({"threshold": round(t, 2), "coverage": keep.mean(), "accuracy_on_kept": correct[keep].mean() if keep.any() else np.nan,
                         "error_rate_flagged": 1-correct[~keep].mean() if (~keep).any() else np.nan})
    thr=pd.DataFrame(thr_rows)
    thr.round(4).to_csv("results/confidence_threshold.csv", index=False)
    fig, ax=plt.subplots(figsize=(5, 3.2))
    ax.plot(thr["threshold"], thr["accuracy_on_kept"], marker="o", ms=3, label="Accuracy on auto-labelled")
    ax.plot(thr["threshold"], thr["coverage"], marker="s", ms=3, label="Share auto-labelled (coverage)")
    ax.axvline(0.6, ls="--", color="grey", lw=0.8)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    ax.set_title("Flagging uncertain transactions for review")
    fig.tight_layout()
    fig.savefig("results/fig_confidence_threshold.png")
    plt.close(fig)

    #5. Learning curve
    lc_rows=[]
    gkf=list(folds("merchant", df, y))
    rng=np.random.default_rng(0)
    for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
        for name in dict.fromkeys(("keyword", "logreg", best)):
            scores=[]
            for tr, te in gkf:
                sub=rng.choice(tr, size=max(50, int(frac*len(tr))), replace=False)
                m=build_model(name).fit(df.iloc[sub], y[sub])
                scores.append(f1_score(y[te], m.predict(df.iloc[te]), average="macro"))
            lc_rows.append({"fraction": frac, "train_size": int(frac * len(gkf[0][0])), "model": MODEL_NAMES[name], "macro_f1": np.mean(scores)})
    lc=pd.DataFrame(lc_rows).drop_duplicates(["fraction", "model"])
    lc.round(4).to_csv("results/learning_curve.csv", index=False)
    fig, ax=plt.subplots(figsize=(5, 3.2))
    for name, g in lc.groupby("model", sort=False):
        ax.plot(g["train_size"], g["macro_f1"], marker="o", ms=3, label=name)
    ax.set_xscale("log")
    ticks=sorted(lc["train_size"].unique())
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks], rotation=30)
    ax.minorticks_off()
    ax.set_xlabel("Training transactions (log scale)")
    ax.set_ylabel("Macro-F1, unseen merchants")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("results/fig_learning_curve.png")
    plt.close(fig)

    #6. Error examples for the discussion
    err=df.loc[~correct, ["description", "amount", "category", "merchant"]].copy()
    err["predicted"]=r["pred"][~correct]
    err["confidence"]=conf[~correct].round(3)
    err.sort_values("confidence", ascending=False).head(40).to_csv("results/error_examples.csv", index=False)

    #7. Final model on all data
    final=build_model(best).fit(df, y)
    joblib.dump({"model": final, "name": best_label}, "models/classifier.joblib")
    print("\nSaved models/classifier.joblib and results/*")


if __name__=="__main__":
    main()
