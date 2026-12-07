# News Source Classification from Headline Links (CIS 4190/5190, Track B)

Predict whether a news link comes from **Fox News** or **NBC News** from its headline words
alone (the leaderboard strips host, section and any word containing a digit, e.g.
`/arkansas-man-sentenced-life-parole-mass-shooting-grocery-store`).

Final model: an equal-weight ensemble of three classifiers trained on about 639k headlines
(course links, our sitemap crawl, and teammate Sihan Wang's crawl including Fox live blogs).

| Model | val20 accuracy (unseen headlines) |
| --- | --- |
| Provided baseline (hashed bag-of-words MLP) | 73.9% |
| Hashed TF-IDF + logistic regression | 88.5% |
| fastText-style network (sub-word EmbeddingBag + MLP) | 88.4% |
| DistilBERT, fine-tuned, re-implemented in plain PyTorch | 88.5% |
| **Ensemble of the three (submitted)** | **89.9%** |

Leaderboard (`url_val16k`, 8,000 links): **96.09%** (final, Nov 24; 96.34% before adding the
teammate links). val20 is 20% of `url_train.csv` with every one of its headlines removed from all
training data, so it measures generalization; the leaderboard is inflated by test headlines that
also appear in the public sitemaps we crawled (see the report, Section 6). The final model
contains **no lookup of training headlines**.

## Repository layout

```
submission_final/   leaderboard files: model.py (3-model ensemble), preprocess.py  [model.pt: see Weights]
submission/         TF-IDF + logistic regression alone (model.py, preprocess.py, model.pt 16 MB)
submission_nn/      fastText-style network (model.py, preprocess.py)
submission_bert/    DistilBERT + WordPiece tokenizer in plain PyTorch (model.py), training history
explore/            extra TF-IDF + slug meta features, not in the ensemble (see Team)
src/
  crawl.py            polite sitemap crawler (robots.txt, 1.5 s delay, cached)
  build_dataset.py    merge, reduce exactly like the leaderboard, dedupe, drop ambiguous headlines
  textutil.py         leaderboard link reduction + labels
  train_tfidf.py      TF-IDF model (CV, ablations, final training)
  train_nn.py         fastText-style network
  export_for_colab.py writes the CSVs the DistilBERT notebook trains on
  make_colab_notebook.py  generates notebooks/finetune_distilbert.ipynb
  build_final.py      merges the three models into submission_final/ (one model.py + one model.pt)
notebooks/finetune_distilbert.ipynb   DistilBERT fine-tuning on a Colab T4
experiments/        CV comparisons, learning curve, ensemble evaluation, port verification, demo.py, results/
data/raw/url_train.csv, data/splits/{train80,val20}.csv
data/teammate/      (not in git) sihan_scraped_dated.csv, sihan_cdx.csv from
                    github.com/33sihan/519-final-project; build_dataset.py merges them if present
```

## Weights and data (not in git: GitHub's 100 MB file limit)

- Model weights, all four models (`final/` = `submission_final/model.pt` 285 MB, `fasttext/`,
  `distilbert/`, `tfidf/`): <https://huggingface.co/Potatodawang/fox-nbc-headline-classifier>
- Dataset, 2,157,832 unique headlines (`data/processed/all_links.csv` as parquet) plus our train80/val20
  split: <https://huggingface.co/datasets/Potatodawang/fox-nbc-headline-links>
- `src/upload_hf.py` re-uploads both after `hf auth login`.

## Reproduce

Python 3.11, CPU is enough for everything except DistilBERT fine-tuning.

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install numpy pandas scikit-learn scipy requests matplotlib transformers
```

1. Crawl and build the dataset
   ```bash
   python src/crawl.py --site fox --since 2000-01-01 --max-sitemaps 1000
   python src/crawl.py --site nbc --since 2005-01-01 --max-sitemaps 1500
   # optional: copy cdx.csv and scraped_dated.csv from github.com/33sihan/519-final-project
   # to data/teammate/sihan_cdx.csv and data/teammate/sihan_scraped_dated.csv
   python src/build_dataset.py
   ```
2. Experiments: `experiments/cv_sklearn.py`, `cv_baseline.py`, `learning_curve.py`, `plot_learning_curve.py`
3. Train the three models (honest version: val20 excluded)
   ```bash
   python src/train_tfidf.py --csv data/processed/all_links.csv --since "FoxNews=2022-01-01,NBC=2015-01-01"
   python src/train_nn.py --csv data/processed/all_links.csv --since "FoxNews=2022-01-01,NBC=2015-01-01" --exclude data/splits/val20.csv --eval data/splits/val20.csv --lr 1e-2 --epochs 6
   python src/export_for_colab.py   # then run notebooks/finetune_distilbert.ipynb on Colab, save model.pt to submission_bert/
   ```
4. Evaluate and package
   ```bash
   python experiments/ensemble_eval.py --linear <honest tfidf model.pt> --nn submission_nn/model.pt --bert submission_bert/model.pt
   python src/build_final.py
   ```
5. Check with the course evaluator (on Windows set `PYTHONUTF8=1`)
   ```bash
   python eval_project_b.py --model submission_final/model.py --preprocess submission_final/preprocess.py --weights submission_final/model.pt --csv data/splits/val20.csv
   ```

## Demo

Classify a few held-out links (or your own) with the final ensemble. The weights are
downloaded from Hugging Face on the first run if `submission_final/model.pt` is missing.

```bash
python experiments/demo.py
python experiments/demo.py https://www.nbcnews.com/... /some-headline-words
```

It prints the prediction and each model's P(NBC) (TF-IDF, fastText, DistilBERT) and their average.

## Team

Yuxin Gao, Sihan Wang ([parallel wide-and-deep model and crawl](https://github.com/33sihan/519-final-project)),
Yifan Wei ([TF-IDF experiments and crawl](https://github.com/yifan9898/cis5190-projB)).

### Explore model: section-aligned TF-IDF (Yifan Wei)

`explore/` holds an extra TF-IDF model that we tried but did not put in the submitted ensemble.
It tests whether better-matched training data can replace sheer volume.

- **What it is:** hashed word 1–2-gram and char 2–5-gram TF-IDF plus slug-shape meta features
  (word count, character length, last-word length, first and last word, a stray `s`), fed to a
  logistic regression and exported as a single `nn.Module` (`explore/model.py`, `explore/preprocess.py`).
- **What we found:** splitting its errors by URL section showed that NBC video links were badly
  under-covered by the scraped data.
- **What we changed:** scraped NBC video pages specifically, recovered Fox live-news links from the
  Internet Archive CDX index, and reweighted scraped links per label so each section appears as often
  as in the provided links.
- **Result on val20:** trained on about 136k section-aligned links with every val20 headline removed,
  it reaches 88.6%, on par with the 637k-link TF-IDF (88.5%).
- **Diversity:** its errors overlap less with fastText and DistilBERT (0.44–0.49) than those two
  overlap with each other (0.54). Adding it to fastText + DistilBERT raises val20 from 88.9% to 90.2%,
  but the gain is not significant on 959 links (McNemar p ≈ 0.07), so the submission is unchanged.

Run the analysis with honest weights (all trained without val20):

```bash
python experiments/explore_diversity_val20.py --tfidf <honest tfidf model.pt> \
    --nn submission_nn/model.pt --bert submission_bert/model.pt --explore <honest explore model.pt>
```

`experiments/results/explore_val20_member_probs.csv` holds each model's P(NBC) on val20.
The `fasttext`, `bert` and `explore` columns come from models that never saw val20 (the numbers in report §3.4).
The `tfidf` column is the submitted TF-IDF, which was retrained with val20 added back, so its 99.1% on val20
is not a held-out score; the honest TF-IDF scores 88.5%.

Training code, scrapers and the honest explore weights recipe (`train_linear.py --exclude data/splits/val20.csv`)
are in [yifan9898/cis5190-projB](https://github.com/yifan9898/cis5190-projB).

## Report

The written report and video are submitted on Gradescope.
