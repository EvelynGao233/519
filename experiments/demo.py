"""Demo: classify a few news links with the final 3-model ensemble.

    python experiments/demo.py                      # the built-in held-out examples
    python experiments/demo.py URL_OR_SLUG [...]    # your own links

Links are reduced exactly like the leaderboard does (site name, section and words with
digits removed), so a full link and its '/headline-part' give the same prediction.

The weights (submission_final/model.pt, 285 MB) are not in git. If the file is missing,
it is downloaded once from Hugging Face:
https://huggingface.co/Potatodawang/fox-nbc-headline-classifier (final/model.pt)
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission_final"))
from model import get_model  # noqa: E402
from preprocess import reduce_url, slug_to_text  # noqa: E402

WEIGHTS = ROOT / "submission_final" / "model.pt"
WEIGHTS_URL = ("https://huggingface.co/Potatodawang/fox-nbc-headline-classifier"
               "/resolve/main/final/model.pt")

# Links from our validation split (val20). fastText and DistilBERT were trained without
# these headlines, but the submitted TF-IDF model was retrained on all data, val20
# included, so these are not unseen by the whole ensemble. For links no member has
# seen, pass ones published after training on the command line. The last one is a
# miss, kept on purpose.
EXAMPLES = [
    ("https://www.foxnews.com/opinion/david-marcus-now-time-nuke-filibuster", "FoxNews"),
    ("https://www.nbcnews.com/select/shopping/best-portable-blenders-rcna99130", "NBC"),
    ("https://www.foxnews.com/world/170-dead-thousands-displaced-floods-sweep-kenya", "FoxNews"),
    ("https://www.nbcnews.com/news/us-news/"
     "explosion-mississippi-chemical-plant-causes-ammonia-leak-evacuations-rcna242296", "NBC"),
]


def ensure_weights() -> None:
    if WEIGHTS.exists():
        return
    print(f"{WEIGHTS.relative_to(ROOT)} not found, downloading 285 MB from Hugging Face ...")
    tmp = WEIGHTS.with_suffix(".part")
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    tmp.rename(WEIGHTS)


def main(argv: list[str]) -> None:
    examples = [(u, None) for u in argv] if argv else EXAMPLES
    ensure_weights()
    model = get_model()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()

    slugs = [reduce_url(u) for u, _ in examples]
    texts = [slug_to_text(s) for s in slugs]
    probs = model.member_probs(texts)  # P(NBC) from TF-IDF, fastText, DistilBERT
    preds = model.predict(texts)

    width = max(len(s) for s in slugs)
    print(f"\n{'headline part':{width}s}  {'predicted':9s} {'truth':8s} P(NBC): tfidf  fasttext  bert   average")
    for slug, (_, truth), p, pred in zip(slugs, examples, probs, preds):
        mark = "" if truth is None else ("ok" if pred == truth else "WRONG")
        tf, ft, bert = (float(x) for x in p)
        print(f"{slug:{width}s}  {pred:9s} {truth or '-':8s}        {tf:5.2f}  {ft:8.2f}  {bert:4.2f}   "
              f"{(tf + ft + bert) / 3:5.2f}  {mark}")


if __name__ == "__main__":
    main(sys.argv[1:])
