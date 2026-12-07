# Fox or NBC? News Source from Headline Links

CIS 4190/5190 Fall 2026 final project, Track B (News Source Classification).
Team: Yuxin Gao, Sihan Wang, Yifan Wei.

Given only the headline part of a news link (the leaderboard removes the host, the section and
every word containing a digit, e.g. `/arkansas-man-sentenced-life-parole-mass-shooting-grocery-store`),
predict whether the article is from Fox News or NBC News.

- **Dataset:** <https://huggingface.co/datasets/Potatodawang/fox-nbc-headline-links>
  (2,157,832 unique labelled headlines from both outlets' public sitemaps, plus our train80/val20 split)
- **Weights:** <https://huggingface.co/Potatodawang/fox-nbc-headline-classifier>
- **Report and video:** submitted on Gradescope

## Results

val20 is a fixed 20% of `url_train.csv` (959 links). Every val20 headline, including scraped copies,
is removed from all training data, so val20 measures accuracy on headlines a model has never seen.

| Model | val20 |
| --- | --- |
| Provided baseline (hashed bag-of-words + MLP) | 73.9% |
| Hashed TF-IDF + logistic regression | 88.5% |
| fastText-style network (sub-word EmbeddingBag + MLP) | 88.4% |
| DistilBERT, fine-tuned, re-implemented in plain PyTorch | 88.5% |
| **Ensemble of the three (submitted)** | **89.9%** |

Leaderboard (8,000 hidden links): **96.09%** for the submitted ensemble, against 75.5% for the
baseline. The leaderboard is higher than val20 because most test headlines also appear in the public
sitemaps we crawled (report §3.3). The final model contains no lookup of training headlines.

## Repository layout

```
submission_final/     leaderboard submission: model.py (3-model ensemble), preprocess.py
                      (model.pt, 285 MB, is on Hugging Face)
submission/           TF-IDF + logistic regression alone (model.py, preprocess.py, model.pt)
submission_nn/        fastText-style network
submission_bert/      DistilBERT and its WordPiece tokenizer in plain PyTorch, training history
explore/              section-aligned TF-IDF with slug features (Yifan Wei), not in the ensemble

src/
  crawl.py            sitemap crawler (robots.txt, 1.5 s delay, back-off, cache)
  build_dataset.py    merge, reduce like the leaderboard, dedupe, drop ambiguous headlines
  textutil.py         leaderboard link reduction and labels
  train_tfidf.py      TF-IDF model: CV, ablations, final training
  train_nn.py         fastText-style network
  export_for_colab.py CSVs for the DistilBERT notebook
  make_colab_notebook.py  generates notebooks/finetune_distilbert.ipynb
  build_final.py      merges the three models into submission_final/ (one model.py, one model.pt)
  upload_hf.py        uploads the dataset and weights to Hugging Face

notebooks/finetune_distilbert.ipynb   DistilBERT fine-tuning on a Colab T4
experiments/          CV comparisons, learning curve, ensemble evaluation, BERT port check,
                      explore diversity analysis, demo, results/ (logs and JSON behind every number)
report/               final report (report.pdf), its source (report.tex) and figure
data/raw/url_train.csv            provided links
data/splits/{train80,val20}.csv   our split of the provided links
```

Not in git: crawled data (`data/scraped`, `data/processed`, rebuilt by the scripts below or
downloaded from Hugging Face), teammate crawl files (`data/teammate`), weights other than
`submission/model.pt`, and the course starter folder (`starter/Proj B Template/`).

## Reproduce

Python 3.11. A CPU is enough for everything except DistilBERT fine-tuning.

```bash
python -m venv .venv
.venv/Scripts/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install numpy pandas scikit-learn scipy requests matplotlib transformers huggingface_hub
```

1. Crawl and build the dataset
   ```bash
   python src/crawl.py --site fox --since 2000-01-01 --max-sitemaps 1000
   python src/crawl.py --site nbc --since 2005-01-01 --max-sitemaps 1500
   # optional: cdx.csv and scraped_dated.csv from github.com/33sihan/519-final-project,
   # saved as data/teammate/sihan_cdx.csv and data/teammate/sihan_scraped_dated.csv
   python src/build_dataset.py
   ```
2. Model selection: `experiments/cv_sklearn.py`, `cv_baseline.py`, `learning_curve.py`
3. Train the three models with val20 excluded
   ```bash
   python src/train_tfidf.py --csv data/processed/all_links.csv --since "FoxNews=2022-01-01,NBC=2015-01-01" \
       --exclude data/splits/val20.csv --eval data/splits/val20.csv --out experiments/tmp.pt
   python src/train_nn.py --csv data/processed/all_links.csv --since "FoxNews=2022-01-01,NBC=2015-01-01" \
       --exclude data/splits/val20.csv --eval data/splits/val20.csv --lr 1e-2 --epochs 6
   python src/export_for_colab.py   # then run notebooks/finetune_distilbert.ipynb, save model.pt to submission_bert/
   ```
4. Evaluate the ensemble, then package the submission
   ```bash
   python experiments/ensemble_eval.py --linear experiments/tmp.pt --nn submission_nn/model.pt --bert submission_bert/model.pt
   python src/train_tfidf.py --csv data/processed/all_links.csv --since "FoxNews=2022-01-01,NBC=2015-01-01"   # final TF-IDF, all data
   python src/build_final.py
   ```
5. Check with the course evaluator (on Windows set `PYTHONUTF8=1`)
   ```bash
   python "starter/Proj B Template/eval_project_b.py" --model submission_final/model.py \
       --preprocess submission_final/preprocess.py --weights submission_final/model.pt --csv data/splits/val20.csv
   ```
6. Report figure: `python experiments/plot_report_figures.py`

## Demo

Classify a few held-out links, or your own, with the final ensemble. If `submission_final/model.pt`
is missing, it is downloaded from Hugging Face on the first run.

```bash
python experiments/demo.py
python experiments/demo.py https://www.nbcnews.com/... /some-headline-words
```

It prints each model's P(NBC) (TF-IDF, fastText, DistilBERT), their average and the prediction.

## Explore model: section-aligned TF-IDF (Yifan Wei)

`explore/` is a TF-IDF model we tried but did not add to the submitted ensemble. It tests whether
training data matched to the provided links can replace sheer volume.

- **Model:** hashed word 1–2-gram and char 2–5-gram TF-IDF plus slug-shape features (word count,
  character length, last-word length, first and last word, a stray `s`), logistic regression,
  exported as one `nn.Module`.
- **Data:** errors split by URL section showed that NBC video links were barely covered by the scraped
  data, so NBC video pages and Fox live-news links (Internet Archive CDX) were scraped, and scraped links
  were reweighted per label so each section appears as often as in the provided links.
- **val20:** trained on about 136k aligned links with val20 removed, it reaches 88.6%, on par with
  the 637k-link TF-IDF (88.5%).
- **Diversity:** its errors overlap less with fastText and DistilBERT (0.44–0.49) than those two do
  with each other (0.54). Adding it to fastText + DistilBERT raises val20 from 88.9% to 90.2%
  (McNemar p ≈ 0.07, not significant on 959 links), so the submission is unchanged.

```bash
python experiments/explore_diversity_val20.py --tfidf experiments/tmp.pt \
    --nn submission_nn/model.pt --bert submission_bert/model.pt --explore <explore model.pt trained without val20>
```

`experiments/results/explore_val20_member_probs.csv` holds each model's P(NBC) on val20. The
`fasttext`, `bert` and `explore` columns come from models that never saw val20. The `tfidf` column is
the submitted TF-IDF, which was retrained with val20 included, so its 99.1% there is not a held-out
score (the held-out TF-IDF scores 88.5%).

Training code and scrapers for this model: [yifan9898/cis5190-projB](https://github.com/yifan9898/cis5190-projB).

## Team

- **Yuxin Gao:** sitemap crawler and dataset, TF-IDF and fastText models, DistilBERT fine-tuning and
  port, ensemble and submissions, memorization and drift analyses.
- **Sihan Wang:** second sitemap crawl and CDX recovery of Fox live blogs, wide-and-deep model
  ([33sihan/519-final-project](https://github.com/33sihan/519-final-project)), demo script.
- **Yifan Wei:** section-level error analysis, NBC video and Fox live-news crawls, the explore model and
  diversity analysis ([yifan9898/cis5190-projB](https://github.com/yifan9898/cis5190-projB)).
