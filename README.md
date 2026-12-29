# Cycling Manager: predicting Grand Tour results with ML

> *Reluctantly made public. I was still hoping to be the first to win it with AI.*

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.10-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![MongoDB](https://img.shields.io/badge/MongoDB-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![MLflow](https://img.shields.io/badge/MLflow-1.29-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![tests](https://github.com/Michiel-DK/cycling_manager/actions/workflows/pythonpackage.yml/badge.svg)](https://github.com/Michiel-DK/cycling_manager/actions/workflows/pythonpackage.yml)

**[Read the visual architecture digest](https://michiel-dk.github.io/cycling_manager/)**: the v1 to v2 story, the benchmark and the lessons, as a page.

Can a model pick who finishes near the front of a Grand Tour stage? This project has chased that question since 2022, originally with the goal of **beating a cycling prediction game with an ML model**. Along the way it turned into a long, honest case study in what actually works on messy, imbalanced sports data (and what doesn't).

It scrapes years of [ProCyclingStats](https://www.procyclingstats.com/) results, rider profiles, and stage-profile/finish images into MongoDB, then predicts each rider's finishing position per stage.

This public repo is a squashed snapshot of a private history that runs from September 2022 to 2026. The scraper, the data pipeline and both model generations were written by hand: 343 commits between 6 September 2022 and 26 December 2025, none with an AI co-author trailer. The first Claude-assisted commit in that history is dated 21 April 2026 and belongs to the refactor and benchmark work described below. The commits themselves are not here, and the per-run result files were never committed.

<p align="center">
  <img src="docs/img/ndcg_v1_v2.png" alt="Bar chart: v1 LSTM encoder-decoder scores NDCG@5 0.214, v2 with image autoencoders scores 0.310, both on the held-out Giro 2026" width="560">
</p>

---

## Two architecture eras, honestly benchmarked

Both generations were re-scored on one common out-of-sample holdout (**Giro 2026**, held out of train/val), graded by NDCG@5 on top-25 finishers:

| Era | Approach | NDCG@5 |
|---|---|---|
| **v1** (2024) | Hand-built LSTM encoder-decoder (rider-season history to tour stages) | 0.214 |
| **v2** (2025) | v1 + pretrained Conv2D **image autoencoders** (stage-profile and finish images) | **0.310** [^1] |

[^1]: Coverage caveat: v1 was scored on 183 of 184 riders with its image inputs masked (the 2026 images are not in the 2024 image store), v2 on 123 of 184 riders (the encoded-image pipeline drops riders without encodable stage images). The two numbers are therefore not on the identical rider set; the gap is indicative, not exact. Method in [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

A later tabular baseline beat both neural generations on the same holdout; no number for it is published here. That generation is the one I still play with, so it is developed privately.

## The debugging war stories (the actually-useful part)

Getting v1/v2 to train at all meant walking into every classic imbalanced-learning trap:

1. **Majority-class collapse.** Only ~5% of riders finish top-10, so the model kept collapsing to "predict everyone negative" around epoch 10-14. I threw the whole fancy toolbox at it, focal loss, class weights, stratified batching, warmup LR, a 4-class reformulation, and **every one of them made it worse or broke**. What finally trained was boring: **plain BCE with regularization**. The stacked-tricks config (S8) collapsed outright, while plain BCE with reg 0.1 trained to AUC 0.643 and focal loss with the same fix scored a similar 0.638, so the fancy loss was not the differentiator. The 0.742 that the docs call the old best (`autoencoder_binary_v2`) is older: it came from the pre-fix run that still had the masking bug below, used lighter regularization than intended (params were not being passed to the model), and scored a top-10 target where the post-fix runs score top-25, so the two are not directly comparable. The same "Old Best" table also lists an `autoencoder_multi` run at AUC 0.785 with recall 0.150; the docs say nothing more about that run, so I do not call 0.742 the highest number ever logged. Details in the "All S9 runs compared" section of [`docs/DECISIONS.md`](docs/DECISIONS.md). Lesson: the boring loss was the one that trained, and the headline number needs its asterisk.

2. **The silent masking bug.** Padded timesteps were filled with `-9999`, but the `Masking` layer was set to ignore `-1000`. The mismatch meant the model was **training on padding tokens**, and it's the likely cause of a nasty `val_loss` regression from 0.33 to 4.6. Everything ran without error; the results were just quietly wrong.

3. **The one-character typo that cost a whole version.** Recovering the v1 2024 checkpoint hinged on a single misspelled race-type string (`'one_day'`) that had silently broken feature mapping.

4. **Metrics lying to me.** On the 4-class experiment the masked precision came out as exactly `1.0` or `0.0`. The metric wasn't handling multi-class, so I couldn't even trust what I was reading while debugging.

These are written up in full in [`DECISIONS.md`](docs/DECISIONS.md) (what was tried and why, sprint by sprint), [`REVIEW.md`](docs/REVIEW.md) (code issues found), and [`BENCHMARK.md`](docs/BENCHMARK.md) (how the two eras were scored, and the seven-update saga of getting the 2024 checkpoint to load again).

## Result

The 2026 season, played with the current private generation in the Scorito fantasy game:

| Race | Placing | Field | Percentile |
|---|---|---|---|
| Giro d'Italia 2026 | 2,089th | 44,451 players | top 5% |
| Tour de France 2026 | 686th | 93,902 players | top 1% |
| Vuelta a España 2026 | 330th | 38,519 players | top 1% |

Those are my own claims from the game's standings; this repo holds no receipt for them, and the model that made the picks is not in it. What is in it is everything that model was built on top of.

## Stack

TensorFlow/Keras (LSTM encoder-decoder + Conv2D autoencoders) · MongoDB · MLflow · Docker (compose file for Mongo, MLflow, Postgres and MinIO) · BeautifulSoup scraper with HTML fixtures under test.

## Install

The MongoDB database with the results and images is not in this repository, so nothing here can be retrained or re-scored from a clone alone. What does run from a clone is the unit tests and the scorer's self-test. They need Python 3.10, but no TensorFlow and no database:

```bash
git clone https://github.com/Michiel-DK/cycling_manager.git
cd cycling_manager
python3.10 -m venv .venv
source .venv/bin/activate
pip install beautifulsoup4 pandas numpy scikit-learn pytest

pytest -q tests
python scripts/legacy_benchmark/scorer.py
```

The full TensorFlow 2.10 stack is only useful if you bring your own data. `requirements.txt` leaves out four packages the scraper and training code import, so they are installed separately. On an Apple Silicon Mac, in a second virtual environment:

```bash
python3.10 -m venv .venv-full
source .venv-full/bin/activate
# the pinned grpcio 1.51.1 has no Apple Silicon wheel, so use a later one
pip install --upgrade pip
grep -v '^grpcio==' requirements.txt > /tmp/requirements-mac.txt
pip install --only-binary grpcio grpcio==1.54.3 -r /tmp/requirements-mac.txt
pip install pymongo tqdm cloudscraper minio
```

On x86-64 Linux the pinned grpcio does have a wheel: upgrade pip as above, then run `pip install -r requirements.txt` and the last line.

## Running it

Every command in this block connects to MongoDB, and training reads its data from there, so none of it can be run from a clone alone.

```bash
# Back up the Mongo database
python -m cycling_manager.mongodb

# Scrape results + images
python -m cycling_manager.scraper.scraper_tabular2025_orig
python -m cycling_manager.scraper.scraper_img

# Preprocess images into the DB
python -m cycling_manager.autoencoder.preproc_imgs
```

See [`MODEL_TRAINING_GUIDE.md`](docs/MODEL_TRAINING_GUIDE.md) and [`QUICK_REFERENCE.md`](docs/QUICK_REFERENCE.md) for training. The scoring harness lives in `scripts/legacy_benchmark/` (`python scripts/legacy_benchmark/scorer.py` runs its self-test without any data).

---

<sub>The scraper, pipeline and v1/v2 models (2022 to 2025, 343 commits) were written by hand, before any agent assistance; the 2026 refactor, the benchmark harness and the documentation were built with the help of [Claude Code](https://claude.com/claude-code).</sub>
