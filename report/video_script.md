# Video script: Fox or NBC? (about 9.5 minutes)

Slides: https://claude.ai/artifact/4upQLyCEBNJ97A4EhzF2UV (the same text is in each slide's speaker notes).
Each person records their own part as a screen recording with voice-over. Every slide's footer says who is speaking.

| Part | Speaker | Slides | Time |
| --- | --- | --- | --- |
| 1. Problem and constraints | Yifan Wei | 1–3 | 1:40 |
| 2. Data collection and cleaning | Sihan Wang | 4–6 | 2:25 |
| 3. Final model, leaderboard, live demo | Yuxin Gao | 7–10 | 3:45 |
| 4. Exploratory analysis and wrap-up | Yifan Wei | 11–13 | 2:10 |

Swap names freely if you split the parts differently. Just keep each person's part in one voice.

---

## Part 1 · Yifan Wei

**Slide 1, cover (15 s).** Hi, we are Yuxin Gao, Sihan Wang and Yifan Wei, and this is our final project for Track B, news source classification. I'm Yifan, and I'll start with the problem. Sihan will cover our data, and Yuxin will cover the model, the leaderboard and a live demo. I'll come back at the end for our exploratory analysis.

**Slide 2, the task (40 s).** The task is binary classification. We get a news link and predict whether it is from Fox News or NBC News. The catch is what the model actually sees. The leaderboard strips the website name, the section, and every word that contains a digit, like the year or the article ID. So from this NBC link, the model only gets "arkansas man sentenced life parole mass shooting grocery store". That's the headline words and nothing else. We're scored by accuracy on 8,000 hidden links. We were given 4,800 labelled training links and a small baseline network.

**Slide 3, backend rules (45 s).** Three rules from the evaluation backend shaped every decision we made. First, inference runs on a CPU in under seven minutes, with a fixed set of libraries. Notably, there's no Hugging Face transformers library. Second, the backend builds our model with no arguments and loads model.pt as a state dict, so every tensor needs a shape that's fixed in the code. A normal scikit-learn vocabulary, whose size depends on the data, won't survive that. Third, prepare_data must return exactly one input per row, so all data cleaning happens offline. Our starting point was the provided baseline: 73.9 percent on our held-out split and 75.5 percent on the leaderboard. Now Sihan will explain how we got more data.

## Part 2 · Sihan Wang

**Slide 4, crawling (50 s).** Thanks, Yifan. Scraping more links was required for this track. Instead of loading millions of article pages, we used each site's public XML sitemaps. Both sites list their sitemap indexes in robots.txt. Fox paginates its articles 5,000 links per page, 334 pages back to 2014, and NBC splits them by month and type. Each sitemap entry gives us an article URL and its date, so a few hundred requests gave us 2.54 million links. The crawler is polite: it checks robots.txt for every URL, waits a second and a half between requests, backs off when the site says slow down, and caches everything. We found one gap. About 5 percent of the provided Fox links are live blogs, which never appear in any sitemap, so I recovered those URLs from the Internet Archive's CDX index.

**Slide 5, cleaning (50 s).** The key cleaning rule is that training inputs must look exactly like test inputs. We keep only Fox and NBC links and label each one by its website. No model is involved in labelling. Then we reduce every link using the leaderboard's own reduction code, which we copied into our preprocess.py, so training and test go through the same function. We drop empty headlines and duplicates, and we drop 1,141 headlines that appear under both outlets, like "live updates", because they can't be labelled. To check the crawl, we measured how many of the provided headlines it recovers, since the test set comes from the same distribution. Our first NBC crawl recovered only 94 percent. Adding election pages and old slideshows raised that to 99.9. On the Fox side, the live-blog links raised coverage from 89.6 to 93.9 percent.

**Slide 6, dataset (45 s).** In the end we have 2,157,832 unique labelled headlines, about 450 times the provided data, and it's public on Hugging Face. For training we use about 634,000 of them: Fox from 2022 on and NBC from 2015 on, plus the live blogs. That's because Fox changed its URL style around 2022, which Yifan will come back to. For internal evaluation we hold out val20, which is 20 percent of the provided links. Every one of those headlines is removed from training, including copies we scraped, so val20 measures accuracy on headlines a model has never seen. Now Yuxin will talk about the model.

## Part 3 · Yuxin Gao

**Slide 7, model iterations (55 s).** Thanks, Sihan. This chart shows accuracy on val20, our unseen headlines, and each step changes one thing. The baseline is at 73.9. Replacing it with a TF-IDF logistic regression over word and character n-grams, on the same small data, gives 82.1. We picked those features with grouped 5-fold cross-validation. Training the same model on our 634,000 scraped links jumps to 88.5, so data was the biggest single win. A fastText-style network reaches 88.4, and a fine-tuned DistilBERT 88.5. They are about equally good on their own, but they make different mistakes. Averaging the three gives our final model: 89.9 percent, 16 points above the baseline.

**Slide 8, the ensemble and the DistilBERT port (60 s).** Here are the three members. The TF-IDF model hashes word and character n-grams into a million buckets each, so all its weights have fixed shapes and survive the backend's loader. The fastText-style network averages sub-word embeddings and runs a small MLP on top. The third is DistilBERT, and this is our code exploratory component. The backend has no transformers library, so after fine-tuning on Colab we re-implemented DistilBERT and its WordPiece tokenizer in plain PyTorch, with the same module names, so the fine-tuned weights load unchanged. The vocabulary can't be a separate file, so it's stored inside model.pt as a byte buffer. We checked the port against Hugging Face: the tokens matched on all 966 test strings and the logits were identical. The final model averages the three models' probability of NBC.

**Slide 9, leaderboard (35 s).** On the leaderboard, our final ensemble scores 96.09 percent, against 75.5 for the baseline. On our own unseen split it's 89.9 against 73.9. Yifan will explain later why the leaderboard number is so much higher. All three models fit in one model.pt of 285 megabytes, and the official evaluator scores the 8,000 links in about 36 seconds on a laptop CPU, well inside the seven-minute limit. Now let me show it running.

**Slide 10, live demo (75 s). Switch to the terminal.** This is our demo script, experiments/demo.py. It reduces each link exactly like the leaderboard does, runs all three models, and prints each model's probability of NBC and the average.

> Run `python experiments/demo.py`

The first one, an opinion headline, all three models are sure it's Fox. The blender headline is NBC's shopping section, and all three say NBC. On the Kenya floods headline the models disagree: BERT leans NBC, but the other two say Fox, and the average gets it right. The last one is a miss we kept on purpose: the chemical plant explosion is NBC, but the average lands at 0.49, just on the Fox side.

Now some headlines from today, published after our crawl, so no model has seen them.

> Paste one Fox and one NBC link from today's front pages: `python experiments/demo.py "<fox link>" "<nbc link>"`. Read out the two predictions, whether right or wrong.

Back to Yifan for our analysis.

## Part 4 · Yifan Wei

**Slide 11, learning or recall (60 s).** Thanks, Yuxin. For our exploratory analysis we asked: how much of a leaderboard score is real learning, and how much is just recalling headlines seen in training? To test it, we put an exact-match lookup of all 2.16 million crawled headlines in front of the TF-IDF model and submitted it once. The leaderboard went from 96.95 to 98.21 percent, but on our unseen headlines it stayed at exactly 88.4. So the gain was pure recall. Working backwards, about 85 percent of the test headlines appear word for word in the public sitemaps. We felt a lookup table was exploiting that overlap, so our final model has no lookup, and we choose models by val20. This also explains a strange result: on the leaderboard our ensemble scored below the TF-IDF model alone, even though it's 1.4 points better on unseen headlines, because TF-IDF memorizes its training data more.

**Slide 12, Fox URL drift (45 s).** Our second finding was a surprise. On 8,000 random scraped links, most of them Fox articles from 2014 to 2021, the ensemble scored only 51.9 percent, about a coin flip. The reason is that Fox changed how it writes links around 2022. Older Fox slugs keep small words like "of" and "to", while newer ones drop them. Our model learned from recent links, so it reads old Fox headlines as NBC. The test set follows the new style, so our score isn't hurt, but it shows the model partly learns each outlet's URL style, not just what it writes about.

**Slide 13, takeaways (25 s).** To wrap up: more data was our biggest win, lifting one model from 82 to 88.5 percent on unseen headlines. Combining three different models took us to 89.9, 16 points above the baseline. And since the leaderboard rewards recall, we judged every model on headlines it had never seen. Our code and dataset are linked here. Thanks for watching.

---

## Live demo setup (Yuxin, before recording)

1. In PowerShell, from the repository root:
   ```powershell
   .venv\Scripts\python experiments\demo.py
   ```
   The first run loads three models (a few seconds). If `submission_final\model.pt` is missing, the script downloads it (285 MB) from Hugging Face. Do this once before recording.
2. Pick two fresh links: one from foxnews.com and one from nbcnews.com, published today. Our crawl ended on Nov 24, so no model has seen them. Paste whole links in quotes; the script removes the site, section and IDs itself.
   ```powershell
   .venv\Scripts\python experiments\demo.py "https://www.foxnews.com/..." "https://www.nbcnews.com/..."
   ```
3. Do a dry run. If a fresh link is predicted wrong, keep it: a wrong prediction you explain is fine.
4. Use a large terminal font (about 18 pt) so the table is readable in the recording.

Note on the built-in examples: they come from val20. The submitted TF-IDF was retrained with val20 included, so say "examples from our validation split" rather than "headlines it has never seen". The fresh links in step 2 are the truly unseen ones.

## Recording checklist

- Total length is at most 10 minutes. These parts add up to about 9.5.
- Each person narrates their own part and says their name at the start.
- Upload the video file itself to Gradescope, not a link.
