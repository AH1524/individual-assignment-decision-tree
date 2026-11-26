"""
Clinic no-shows: classification tree and overbook/hold rule.

Reproduces every number used in the assignment slides.
Run:  .venv/bin/python analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

RANDOM_STATE = 42
TEST_SIZE = 0.30
MAX_DEPTH = 3
MIN_SAMPLES_LEAF = 10
# Empty slot when we hold and the patient misses.
COST_EMPTY = 120
# Overtime + copay refund when we overbook and both patients come.
COST_DOUBLE = 60
# One-provider clinic: 8 slots × 5 days × 50 weeks.
ANNUAL_VOLUME = 2000

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

ALL_COLS = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]
# The two descriptors that actually separate no-shows in this file.
FEATURE_COLS = ["prior_no_shows", "sms_reminder"]

APPOINTMENT_D = {
    "lead_time_days": 21,
    "prior_no_shows": 1,
    "age": 27,
    "distance_miles": 9.5,
    "sms_reminder": 0,
    "new_patient": 1,
    "appointment_hour": 15,
}

APPOINTMENT_E = {
    "lead_time_days": 3,
    "prior_no_shows": 0,
    "age": 61,
    "distance_miles": 2.0,
    "sms_reminder": 1,
    "new_patient": 0,
    "appointment_hour": 9,
}


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def cells(y_true, y_pred) -> dict:
    """sklearn order [0, 1]: 1 = no-show. TN/FP/FN/TP with that positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def report(name: str, y_true, y_pred) -> dict:
    c = cells(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    print(f"\n{name}")
    print(f"  TN={c['TN']}  FP={c['FP']}  FN={c['FN']}  TP={c['TP']}")
    print(f"  accuracy={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}")
    return {**c, "accuracy": acc, "precision": prec, "recall": rec}


def dollar_value(tn: int, fp: int, fn: int, tp: int) -> float:
    return 0.0 * tn - COST_DOUBLE * fp - COST_EMPTY * fn + 0.0 * tp


def decide_slot(appointment: dict, model: DecisionTreeClassifier) -> dict:
    """Overbook if the tree predicts a no-show; otherwise hold."""
    row = pd.DataFrame([appointment], columns=FEATURE_COLS)
    pred = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0, 1])
    leaf = int(model.apply(row)[0])
    decision = "overbook" if pred == 1 else "hold"
    return {
        "prediction": "no-show" if pred == 1 else "checked-in",
        "decision": decision,
        "no_show_probability": proba,
        "leaf": leaf,
    }


def leaf_path(model: DecisionTreeClassifier, appointment: dict) -> str:
    """Human-readable questions from the root to the leaf this row lands in."""
    tree = model.tree_
    feature = tree.feature
    threshold = tree.threshold
    left = tree.children_left
    right = tree.children_right
    node = 0
    steps = []
    row = pd.DataFrame([appointment], columns=FEATURE_COLS)
    while left[node] != right[node]:
        fname = FEATURE_COLS[feature[node]]
        cut = threshold[node]
        value = float(row.iloc[0][fname])
        if value <= cut:
            steps.append(f"{fname} = {value:g} <= {cut:g}")
            node = int(left[node])
        else:
            steps.append(f"{fname} = {value:g} > {cut:g}")
            node = int(right[node])
    share_show, share_noshow = tree.value[node][0]
    n = int(tree.n_node_samples[node])
    majority = "no-show" if share_noshow > share_show else "checked-in"
    steps.append(
        f"leaf {node}: {n} training appointments, "
        f"{share_noshow:.1%} no-show (class {majority})"
    )
    return " -> ".join(steps)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda x: f"{x:.2f}")

    df = pd.read_csv(ROOT / "clinic_appointments.csv")
    print("=== Data ===")
    print(f"rows, cols: {df.shape}")
    print(f"columns: {list(df.columns)}")
    n_noshow = int((df["no_show"] == "no-show").sum())
    print(f"no-shows: {n_noshow} of {len(df)} ({n_noshow / len(df):.1%})")
    print(df[ALL_COLS].describe())

    print("\nNo-show rate by prior_no_shows:")
    by_prior = (
        df.assign(is_noshow=(df["no_show"] == "no-show").astype(int))
        .groupby("prior_no_shows")["is_noshow"]
        .agg(["mean", "count"])
    )
    print(by_prior)

    print("\nNo-show rate by sms_reminder:")
    print(
        df.assign(is_noshow=(df["no_show"] == "no-show").astype(int))
        .groupby("sms_reminder")["is_noshow"]
        .agg(["mean", "count"])
    )

    y = (df["no_show"] == "no-show").astype(int)
    X = df[FEATURE_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("\n=== Split ===")
    print(f"train: {len(X_train)} ({len(X_train) / len(df):.0%})")
    print(f"test:  {len(X_test)} ({len(X_test) / len(df):.0%})")
    print(f"train no-show rate: {y_train.mean():.1%} ({int(y_train.sum())} of {len(y_train)})")
    print(f"test no-show rate:  {y_test.mean():.1%} ({int(y_test.sum())} of {len(y_test)})")

    # Depth 3 with a 10-row floor on leaves: enough questions to use both
    # signals, not enough to memorize 280 training rows.
    v1 = DecisionTreeClassifier(
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
    )
    v1.fit(X_train, y_train)

    print("\n=== v1 specification ===")
    print(f"family: DecisionTreeClassifier")
    print(f"max_depth: {v1.get_depth()} (cap {MAX_DEPTH})")
    print(f"min_samples_leaf: {MIN_SAMPLES_LEAF}")
    print(f"n_leaves: {v1.get_n_leaves()}")
    print(f"features: {FEATURE_COLS}")
    print("\nText tree:")
    print(export_text(v1, feature_names=FEATURE_COLS, decimals=2))
    print("Features used in splits (from root, then by importance):")
    used = [
        name
        for name, imp in zip(FEATURE_COLS, v1.feature_importances_)
        if imp > 0
    ]
    print(used)
    print(pd.Series(v1.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False))

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(
        v1,
        filled=True,
        feature_names=FEATURE_COLS,
        class_names=["checked-in", "no-show"],
        fontsize=9,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tree_v1.png", dpi=200)
    plt.close(fig)

    y_train_pred = v1.predict(X_train)
    y_test_pred = v1.predict(X_test)
    y_base = np.zeros(len(y_test), dtype=int)

    print("\n=== Fit on test appointments ===")
    base = report("baseline (hold every slot / predict checked-in)", y_test, y_base)
    v1_test = report("v1 on test", y_test, y_test_pred)
    v1_train = report("v1 on train", y_train, y_train_pred)
    print(
        f"\nv1 train accuracy={v1_train['accuracy']:.3f}  "
        f"test accuracy={v1_test['accuracy']:.3f}  "
        f"gap={v1_train['accuracy'] - v1_test['accuracy']:.3f}"
    )

    print("\n=== Value on test appointments ===")
    n_test = len(y_test)
    base_total = dollar_value(base["TN"], base["FP"], base["FN"], base["TP"])
    v1_total = dollar_value(v1_test["TN"], v1_test["FP"], v1_test["FN"], v1_test["TP"])
    print(f"baseline total: ${base_total:,.0f}  per appointment: ${base_total / n_test:,.2f}")
    print(f"v1 total:       ${v1_total:,.0f}  per appointment: ${v1_total / n_test:,.2f}")
    print(f"v1 minus baseline (test set): ${v1_total - base_total:,.0f}")
    print(
        f"at {ANNUAL_VOLUME:,} appointments/year: "
        f"baseline ${base_total / n_test * ANNUAL_VOLUME:,.0f}, "
        f"v1 ${v1_total / n_test * ANNUAL_VOLUME:,.0f}, "
        f"improvement ${((v1_total - base_total) / n_test) * ANNUAL_VOLUME:,.0f}"
    )

    print("\n=== Upcoming appointments ===")
    for label, appt in (("D", APPOINTMENT_D), ("E", APPOINTMENT_E)):
        out = decide_slot(appt, v1)
        print(f"\n{label}: {appt}")
        print(
            f"  leaf={out['leaf']}  P(no-show)={out['no_show_probability']:.3f}  "
            f"predict {out['prediction']}  -> {out['decision']}"
        )
        print(f"  path: {leaf_path(v1, appt)}")

    # Charts for slides (you write the slide text; these are the pictures).
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["Baseline\n(hold every slot)", "v1\n(overbook predicted no-shows)"]
    per = [base_total / n_test, v1_total / n_test]
    bars = ax.bar(labels, per, color=["#7f7f7f", "#1f4e79"], width=0.55)
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Value per test appointment ($)")
    style_axes(ax)
    for bar, val in zip(bars, per):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (1.5 if val >= 0 else -3),
            f"${val:.2f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=11,
        )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "value_per_appointment.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    metrics = ["Accuracy", "Precision\n(no-shows)", "Recall\n(no-shows)"]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, [base["accuracy"], base["precision"], base["recall"]], w, label="Baseline", color="#7f7f7f")
    ax.bar(x + w / 2, [v1_test["accuracy"], v1_test["precision"], v1_test["recall"]], w, label="v1", color="#1f4e79")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of test appointments")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_metrics.png", dpi=200)
    plt.close(fig)

    with open(OUT_DIR / "slide_numbers.txt", "w") as f:
        f.write(f"n={len(df)}\n")
        f.write(f"n_noshow={n_noshow}\n")
        f.write(f"noshow_rate={n_noshow / len(df):.4f}\n")
        f.write(f"n_train={len(X_train)}\n")
        f.write(f"n_test={n_test}\n")
        f.write(f"train_noshow={int(y_train.sum())}\n")
        f.write(f"test_noshow={int(y_test.sum())}\n")
        f.write(f"max_depth={MAX_DEPTH}\n")
        f.write(f"min_samples_leaf={MIN_SAMPLES_LEAF}\n")
        f.write(f"v1_depth={v1.get_depth()}\n")
        f.write(f"v1_leaves={v1.get_n_leaves()}\n")
        f.write(f"baseline_TN={base['TN']}\n")
        f.write(f"baseline_FP={base['FP']}\n")
        f.write(f"baseline_FN={base['FN']}\n")
        f.write(f"baseline_TP={base['TP']}\n")
        f.write(f"baseline_accuracy={base['accuracy']:.4f}\n")
        f.write(f"baseline_precision={base['precision']:.4f}\n")
        f.write(f"baseline_recall={base['recall']:.4f}\n")
        f.write(f"v1_test_TN={v1_test['TN']}\n")
        f.write(f"v1_test_FP={v1_test['FP']}\n")
        f.write(f"v1_test_FN={v1_test['FN']}\n")
        f.write(f"v1_test_TP={v1_test['TP']}\n")
        f.write(f"v1_test_accuracy={v1_test['accuracy']:.4f}\n")
        f.write(f"v1_test_precision={v1_test['precision']:.4f}\n")
        f.write(f"v1_test_recall={v1_test['recall']:.4f}\n")
        f.write(f"v1_train_accuracy={v1_train['accuracy']:.4f}\n")
        f.write(f"baseline_total={base_total:.2f}\n")
        f.write(f"baseline_per={base_total / n_test:.4f}\n")
        f.write(f"v1_total={v1_total:.2f}\n")
        f.write(f"v1_per={v1_total / n_test:.4f}\n")
        f.write(f"annual_volume={ANNUAL_VOLUME}\n")
        f.write(f"annual_baseline={base_total / n_test * ANNUAL_VOLUME:.2f}\n")
        f.write(f"annual_v1={v1_total / n_test * ANNUAL_VOLUME:.2f}\n")
        f.write(
            f"annual_improvement={(v1_total - base_total) / n_test * ANNUAL_VOLUME:.2f}\n"
        )
        for label, appt in (("D", APPOINTMENT_D), ("E", APPOINTMENT_E)):
            out = decide_slot(appt, v1)
            f.write(
                f"{label}_leaf={out['leaf']} {label}_decision={out['decision']} "
                f"{label}_p={out['no_show_probability']:.4f}\n"
            )

    print("\nWrote figures/tree_v1.png, figures/value_per_appointment.png,")
    print("figures/test_metrics.png, and outputs/slide_numbers.txt")


if __name__ == "__main__":
    main()
