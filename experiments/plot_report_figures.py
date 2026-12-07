"""Three-panel line chart for the report: (a) learning curve, (b) per-epoch val20 accuracy,
(c) val20 accuracy for each step of Table 2.

All panels show the provided baseline, as the project description asks.
Reads experiments/results/*.json, writes report/fig_curves.pdf and .png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments" / "results"
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)

base = json.load(open(RES / "baseline.json"))["baseline_train80_val20"] * 100
ensj = json.load(open(RES / "ensemble_val20.json"))
ens = ensj["tfidf + fasttext_nn + distilbert"] * 100
lc = [r for r in json.load(open(RES / "learning_curve.json")) if r["protocol"] == "honest"]
curve = sorted((r["n_train"], r["acc"] * 100) for r in lc if r["name"].startswith("balanced") and "C=" not in r["name"])
allimb = next(r for r in lc if r["name"] == "all (imbalanced)")
prov = next(r for r in lc if r["name"] == "provided train80 only")
nn = json.load(open(RES / "nn_v2.json"))["history"]
bert = json.load(open(RES / "bert_history.json"))["history"]

INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#2e9d5b", "#7a4fc9"
plt.rcParams.update({"font.size": 8})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.6), dpi=200, gridspec_kw={"width_ratios": [1.15, 1, 0.85]})


def style(ax):
    ax.grid(True, color=GRID, lw=0.7, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


# (a) learning curve
a.plot([n for n, _ in curve], [v for _, v in curve], color=BLUE, lw=1.8, marker="o", ms=4,
       label="scraped, balanced", zorder=3)
a.plot([allimb["n_train"]], [allimb["acc"] * 100], color=BLUE, marker="*", ms=10, ls="none",
       markeredgecolor="white", label=f"all links ({allimb['acc']*100:.1f}%)", zorder=4)
a.plot([prov["n_train"]], [prov["acc"] * 100], color=ORANGE, marker="s", ms=5, ls="none",
       markeredgecolor="white", label=f"provided only ({prov['acc']*100:.1f}%)", zorder=4)
a.axhline(base, color=MUTED, lw=1.2, ls="--")
a.text(2.2e3, base + 0.4, f"baseline {base:.1f}%", color=MUTED, fontsize=7)
a.set_xscale("log")
a.set_ylim(73.3, 91)
a.set_xlabel("training links (log scale)")
a.set_ylabel("val20 accuracy (%)")
a.set_title("(a) Accuracy vs. training size", loc="left", fontsize=8.5, fontweight="bold")
a.legend(frameon=False, fontsize=6.5, loc="upper left", title="TF-IDF + LR", title_fontsize=6.5)
style(a)

# (b) training curves
b.plot([h["epoch"] for h in nn], [h["val_acc"] * 100 for h in nn], color=GREEN, lw=1.8, marker="o", ms=4,
       label="fastText-style NN")
b.plot([h["epoch"] for h in bert], [h["val_acc"] * 100 for h in bert], color=PURPLE, lw=1.8, marker="o", ms=3,
       label="DistilBERT (fine-tuned)")
b.axhline(ens, color=INK, lw=1.2, ls=":")
b.text(0.3, ens + 0.35, f"ensemble {ens:.1f}%", color=INK, fontsize=7)
b.axhline(base, color=MUTED, lw=1.2, ls="--")
b.text(0.3, base + 0.35, f"baseline {base:.1f}%", color=MUTED, fontsize=7)
b.set_xlabel("epoch")
b.set_ylabel("val20 accuracy (%)")
b.set_xlim(0, 6.3)
b.set_ylim(72, 92)
b.set_title("(b) Accuracy during training", loc="left", fontsize=8.5, fontweight="bold")
b.legend(frameon=False, fontsize=6.5, loc="center right")
style(b)

# (c) model iterations, steps 0-5 of Table 2
steps = [base, prov["acc"] * 100, ensj["tfidf"] * 100, ensj["fasttext_nn"] * 100, ensj["distilbert"] * 100, ens]
c.plot(range(6), steps, color=INK, lw=1.8, marker="o", ms=4, zorder=3)
c.plot([5], [ens], color=ORANGE, marker="o", ms=6, ls="none", zorder=4)
for i, v in enumerate(steps):
    dx, dy = {0: (0.5, 0.6), 1: (-0.5, 0), 3: (0, -1.9)}.get(i, (0, 0.9))
    c.text(i + dx, v + dy, f"{v:.1f}", ha="center", color=INK, fontsize=6.5)
c.axhline(base, color=MUTED, lw=1.2, ls="--")
c.set_xticks(range(6))
c.set_xlabel("step in Table 2")
c.set_xlim(-0.4, 5.4)
c.set_ylabel("val20 accuracy (%)")
c.set_ylim(72, 92)
c.set_title("(c) Model iterations", loc="left", fontsize=8.5, fontweight="bold")
style(c)

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_curves.{ext}")
print("saved", OUT / "fig_curves.pdf")
