"""Does the explore model (TF-IDF + slug meta features, trained on section-aligned data) add diversity
to the three-model ensemble? Measured on val20. The explore model is not part of the submitted ensemble.

  python experiments/explore_diversity_val20.py \
      --tfidf <held-out tfidf model.pt> --nn submission_nn/model.pt \
      --bert submission_bert/model.pt --explore <held-out explore model.pt>

Every model must be trained with val20 removed. The TF-IDF model.pt on Hugging Face was refit with val20
included, so it overstates its val20 accuracy and distorts error overlap; use a TF-IDF trained with --exclude data/splits/val20.csv instead.
The held-out explore weights come from experiments/train_linear.py in github.com/yifan9898/cis5190-projB,
run with --exclude data/splits/val20.csv.

Prints single-model accuracy, pairwise error overlap, every ensemble combination, and a McNemar paired test
for 3 models -> 4 models; per-link probabilities are saved to experiments/results/explore_val20_member_probs.csv.
"""
import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_weights(model, path):
    sd = torch.load(path, map_location="cpu")
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    if len(ok) < len(own):
        print(f"  WARNING {path}: loaded {len(ok)}/{len(own)} tensors")
    model.load_state_dict(ok, strict=False)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfidf", required=True)
    ap.add_argument("--nn", required=True)
    ap.add_argument("--bert", required=True)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--val", default=str(ROOT / "data/splits/val20.csv"))
    a = ap.parse_args()

    pre = load_module("pre", ROOT / "submission/preprocess.py")
    X, y = pre.prepare_data(a.val)
    y = (np.array(y) == "NBC").astype(int)

    P = {}
    with torch.no_grad():
        m = load_weights(load_module("lin", ROOT / "submission/model.py").Model(), a.tfidf)
        P["tfidf"] = torch.sigmoid(m.logits(X)).numpy()
        m = load_weights(load_module("nnm", ROOT / "submission_nn/model.py").Model(), a.nn)
        P["fasttext"] = m.proba_nbc(X)
        m = load_weights(load_module("bert", ROOT / "submission_bert/model.py").Model(), a.bert)
        P["bert"] = np.concatenate([torch.softmax(m.forward(X[i:i + 64]), -1)[:, 1].numpy()
                                    for i in range(0, len(X), 64)])
        m = load_weights(load_module("explore", ROOT / "explore/model.py").Model(), a.explore)
        P["explore"] = np.concatenate([torch.softmax(m.logits(X[i:i + 256]), -1)[:, 1].numpy()
                                       for i in range(0, len(X), 256)])
    out = ROOT / "experiments/results/explore_val20_member_probs.csv"
    pd.DataFrame({"text": X, "y": y, **P}).to_csv(out, index=False)

    err = {k: (v > 0.5) != y for k, v in P.items()}
    print(f"\nval20 n={len(y)}, true NBC share {y.mean():.3f}")
    print("Single models: accuracy / predicted NBC share")
    for k, v in P.items():
        print(f"  {k:10s} {1 - err[k].mean():.4f} / {(v > 0.5).mean():.3f}")
    print("\nError overlap: share of A's errors that B also gets wrong (lower = more complementary)")
    names = list(P)
    print("  " + " " * 11 + "".join(f"{n:>11s}" for n in names))
    for x1 in names:
        row = "".join(f"{(err[x1] & err[x2]).sum() / max(err[x1].sum(), 1):11.3f}" for x2 in names)
        print(f"  {x1:10s} {row}")

    def ens(keys):
        return np.mean([P[k] for k in keys], axis=0) > 0.5

    print("\nEnsemble combinations (equal-weight mean of P(NBC)):")
    combos = {}
    for r in (2, 3, 4):
        for c in itertools.combinations(names, r):
            combos[" + ".join(c)] = ens(c)
    for k, pred in sorted(combos.items(), key=lambda kv: -((kv[1] == y).mean())):
        print(f"  {(pred == y).mean():.4f}  {k}")

    base, new = combos["tfidf + fasttext + bert"], combos["tfidf + fasttext + bert + explore"]
    b = int(((base == y) & (new != y)).sum())
    c = int(((base != y) & (new == y)).sum())
    print(f"\nSubmitted 3 models -> 4 models with explore: fixes {c}, breaks {b} "
          f"(net {c - b:+d}, {(c - b) / len(y):+.2%})")
    if b + c:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        print(f"McNemar chi2 = {chi2:.2f} (> 3.84 means p < 0.05)")
    print(f"\nPer-link probabilities saved to {out}")


if __name__ == "__main__":
    main()
