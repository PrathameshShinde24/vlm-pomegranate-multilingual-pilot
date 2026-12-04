import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import f1_score, confusion_matrix

LANG_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
OPTS = ["A", "B", "C", "D", "E"]
OPT_NAMES = {"A": "Alternaria", "B": "Anthracnose", "C": "Bact. blight", "D": "Cercospora", "E": "Healthy"}


def script_ok(text, lang):
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return False
    dev = sum("ऀ" <= c <= "ॿ" for c in letters) / len(letters)
    return dev < 0.2 if lang == "en" else dev > 0.6


def mcnemar(df, base, other):
    p = df.pivot_table(index="image", columns="lang", values="correct", aggfunc="first").dropna(subset=[base, other])
    b = int(((p[base] == 1) & (p[other] == 0)).sum())
    c = int(((p[base] == 0) & (p[other] == 1)).sum())
    pval = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, pval, len(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.results, keep_default_na=False)
    errors = int((df["error"] != "").sum())
    df = df[df["error"] == ""].drop_duplicates(["image", "lang", "model"], keep="last").copy()
    df["correct"] = (df["pred_option"] == df["true_option"]).astype(int)
    df["valid"] = df["pred_option"].isin(OPTS).astype(int)
    df["script_ok"] = [script_ok(t, l) for t, l in zip(df["explanation"], df["lang"])]

    langs = [l for l in ["en", "hi", "mr"] if l in df["lang"].unique()]
    rows = []
    for m in df["model"].unique():
        for l in langs:
            d = df[(df["model"] == m) & (df["lang"] == l)]
            rows.append({
                "model": m,
                "language": LANG_NAMES[l],
                "n": len(d),
                "accuracy_%": round(100 * d["correct"].mean(), 2),
                "macro_f1": round(f1_score(d["true_option"], d["pred_option"], labels=OPTS, average="macro", zero_division=0), 3),
                "invalid_answers_%": round(100 * (1 - d["valid"].mean()), 2),
                "explanation_in_right_script_%": round(100 * d["script_ok"].mean(), 2),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    per_class = (df.groupby(["model", "lang", "true_option"])["correct"].mean().mul(100).round(1)
                 .unstack("lang").rename(columns=LANG_NAMES).rename(index=OPT_NAMES, level="true_option"))
    per_class.to_csv(out / "per_class_accuracy.csv")

    tests = []
    for m in df["model"].unique():
        dm = df[df["model"] == m]
        for l in [x for x in langs if x != "en"]:
            if "en" in langs:
                b, c, p, n = mcnemar(dm, "en", l)
                tests.append({"model": m, "comparison": f"English vs {LANG_NAMES[l]}", "paired_images": n,
                              "only_english_right": b, f"only_other_right": c, "p_value_mcnemar_exact": round(p, 4)})
    pd.DataFrame(tests).to_csv(out / "significance.csv", index=False)

    for m in df["model"].unique():
        s = summary[summary["model"] == m]
        fig, ax = plt.subplots(figsize=(5, 3.4))
        bars = ax.bar(s["language"], s["accuracy_%"], color=["#3b5b7a", "#7a8fa3", "#b8c4cf"][: len(s)])
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Diagnosis accuracy by prompt language\n{m}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"accuracy_by_language_{m}.png", dpi=200)
        plt.close(fig)

        pc = per_class.loc[m]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        x = np.arange(len(pc.index))
        w = 0.8 / len(pc.columns)
        for i, col in enumerate(pc.columns):
            ax.bar(x + i * w - 0.4 + w / 2, pc[col], w, label=col, color=["#3b5b7a", "#7a8fa3", "#b8c4cf"][i])
        ax.set_xticks(x, pc.index, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Accuracy per class and language — {m}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"per_class_{m}.png", dpi=200)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(langs), figsize=(4 * len(langs), 3.6))
        axes = np.atleast_1d(axes)
        for ax, l in zip(axes, langs):
            d = df[(df["model"] == m) & (df["lang"] == l)]
            cm = confusion_matrix(d["true_option"], d["pred_option"], labels=OPTS)
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > cm.max() / 2 else "black")
            ax.set_xticks(range(5), [OPT_NAMES[o] for o in OPTS], rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(5), [OPT_NAMES[o] for o in OPTS], fontsize=7)
            ax.set_title(LANG_NAMES[l], fontsize=10)
            ax.set_xlabel("Predicted", fontsize=8)
        axes[0].set_ylabel("True", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{m}.png", dpi=200)
        plt.close(fig)

    wrong = df[df["correct"] == 0][["lang", "true_class", "pred_option", "explanation"]]
    wrong.sample(min(30, len(wrong)), random_state=0).to_csv(out / "wrong_examples.csv", index=False)

    print(summary.to_string(index=False))
    print("\nPer-class accuracy (%):\n", per_class.to_string())
    if tests:
        print("\nSignificance:\n", pd.DataFrame(tests).to_string(index=False))
    print(f"\nAPI errors skipped: {errors}")
    print(f"Files saved in {out}/")


if __name__ == "__main__":
    main()
