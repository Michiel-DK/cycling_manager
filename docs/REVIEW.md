# Cycling Manager — Code Review & Improvement Plan

> **Historical document, written on 2026-04-21. Kept as a record; the unchecked boxes are not a current plan.**

## Current Logic Summary

### Data Flow
```
MongoDB (tabular) ─────→ get_data()
                              │
                    preprocess() — impute missing values (DecisionTree, KNN, SimpleImputer)
                              │    — feature engineering (parcours mapping, targets, points, OHE)
                              │    — filter by year, image availability, bad images (to_check_ls)
                              │
                         split() — temporal split: train (years < end), val (last 3 tours), test (last tour)
                              │
                         get_seq() per rider:
                              │    — build encoder sequence (pre-tour season history)
                              │    — build decoder sequence (tour stages)
                              │    — retrieve profile + finish images from MongoDB
                              │    — pad to fixed lengths with -9999
                              │
                    CyclingModel:
                         encoder: pretrained profile/finish autoencoders + numerical → LSTM → Dense → RepeatVector(21)
                         decoder: encoder output + stage data + images → Dense stack → sigmoid(1)
                              │
                    focal_loss + MaskedPrecision/MaskedRecall
                              │
                    MLflow logging → save model weights + artifacts
                              │
                    get_top_riders() → CSV predictions
```

### Active Training Pipeline
The current active pipeline uses `train_two_stage_final.py` → `train_image_encoder.py`:
- **Stage 1**: Balanced dataset (undersample negatives), stratified batching, warmup LR, focal loss
- **Stage 2**: Full imbalanced dataset, loads stage 1 weights, focal loss continues

---

## Issues Found

### Critical

1. **Debug breakpoints left in production code**
   - `preprocess_v2.py:131` — `if name == 'jonas-vingegaard': import ipdb;ipdb.set_trace()`
   - `sequences_combo.py:167` — `import ipdb; ipdb.set_trace()` when decoder > 21
   - `sequences_combo.py:265, 268, 335, 399, 501, 509` — multiple ipdb breakpoints
   - `sequences_image_encoder.py:69, 217, 243, 246, 298` — scattered breakpoints
   - `preprocess_v2.py:625` — breakpoint in `__main__`
   - These will **hang** the process in production/automated runs

2. **Masking value inconsistency**
   - Encoder masking uses `-1000.` in model layers (`Masking(mask_value=-1000.)`)
   - Tensor padding uses `-9999.` (`to_tensor(default_value=-9999.)`)
   - Loss ignores `-1000.` but padding fills `-9999.` — model may try to learn on padding values
   - The `ignore_class` for SparseCategoricalCrossentropy uses `-9999` but `MaskedRecall`/`MaskedPrecision` mask on `-1000.` — some metrics may include padded samples

3. **Bare `except: pass` swallowing real errors**
   - `sequences_combo.py:526-529` — catches `TypeError` and continues, hiding data issues
   - `train_image_encoder.py:522-524` — model saving failure silently swallowed
   - `preprocess_v2.py:371-378` — multiple bare `try/except: pass` blocks
   - These mask bugs that could corrupt training data or lose models

4. **Prediction CSV hardcoded**
   - `preprocess_v2.py:427` — `vuelta_2025_pred_2108.csv` is hardcoded
   - `train_image_encoder.py:666` — prediction flow always runs "Vuelta 2025" regardless of intent
   - No way to configure which race to predict without editing source code

### Major

5. **Multiple redundant pipelines — unclear which is active**
   - `preprocess.py` vs `preprocess_v2.py` — both exist, different feature sets
   - `sequences_combo.py` vs `sequences_combo_v2.py` vs `sequences_image_encoder.py` — 3 sequence generators
   - `model_combo.py` vs `image_encoder_base.py` vs `model_full_season_v5.py` vs `modern_cycling_model.py` — 4+ model files
   - `train_combo_multi.py` vs `train_image_encoder.py` vs `train_full_season_v5.py` — multiple training scripts
   - Only `train_image_encoder.py` via `train_two_stage_final.py` appears active

6. **Feature count magic numbers**
   - `image_encoder_base.py:167-169` — encoder splits features at hardcoded indices `[:16]`, `[16:20]`, `[20:]`
   - `image_encoder_base.py:247-248` — decoder splits at `[:16]`, `[16:]`
   - If sequence feature order changes, these silently break with no error
   - No named feature mapping between sequence generation and model

7. **No data validation between pipeline stages**
   - Sequences can silently have wrong feature counts (e.g. `if X_encoder_num.to_numpy().shape[-1]<33: import ipdb`)
   - No schema enforcement between `preprocess` output and `sequences` input
   - No assertion that encoder/decoder feature counts match model expectations

8. **Train/test split is fragile**
   - `split()` uses `iloc[-1:]` for test, `iloc[-4:-1]` for val — depends on sort order
   - For prediction mode with `pred=True`, the CSV data gets concatenated, but `split()` doesn't know it's prediction data — it just takes the chronologically last tour
   - No explicit handling of "this is a future race with unknown results"

9. **Performance calculation leakage risk**
   - Rolling windows (`.rolling('500d')`) are computed on the full dataframe before splitting
   - The `.shift(1)` prevents same-race leakage but the window can still see data from races that happen after the tour start if dates are close
   - Cumulative features in `sequences_combo.py:61` use `.cumsum()` **after** the rolling sum — double-accumulating

10. **`run_eagerly=True` and GPU disabled**
    - `image_encoder_base.py:13` — forces eager execution
    - `image_encoder_base.py:3-8` — disables all GPU/MPS
    - This makes training significantly slower (5-10x) — likely a debugging artifact that was never reverted

### Minor

11. **Dead/commented code throughout**
    - `train_image_encoder.py:769-812` — large block of commented-out code
    - `sequences_combo.py` — extensive commented blocks
    - `preprocess_v2.py:459` — no-op rename `{'distance': 'distance'}`
    - `preprocess_v2.py:495` — `merged = merged` (no-op)

12. **No reproducibility controls**
    - Random seeds only set for balanced subset (`np.random.seed(42)`)
    - TensorFlow random seed not set
    - `train_image_encoder.py:821-918` — hyperparameter search uses `random.choice` without seed

13. **Duplicate function definitions**
    - `get_top_riders()` exists in both `utils.py` and `predict.py`
    - `get_all_json()` exists in both `preprocess.py` and `preprocess_v2.py`

14. **MongoDB credentials hardcoded**
    - `preprocess_v2.py:87` — `mongodb://mongo_admin:mongo_admin@localhost:27017`
    - Should use environment variable

15. **`chained_assignment = None` hides pandas warnings**
    - `preprocess_v2.py:27` — suppresses SettingWithCopyWarning globally
    - Masks real copy-vs-view bugs

---

---

## MLflow Experiment Analysis (500 runs across 20 experiments)

### Timeline & Model Evolution

| Period | Experiment | Model Type | Target | Best Val Loss | Best Val Precision | Notes |
|--------|-----------|------------|--------|---------------|-------------------|-------|
| Mar 2023 | `cycling_combo_model` | dense (LSTM enc-dec) | binary | 0.329 | 0.245 | **Original baseline** — simple encoder-decoder, no images |
| Apr 2023 | `cycling_np_model` | dense | binary | 0.350 | 0.414 | Similar arch, best precision of all early models |
| Feb-Mar 2024 | `cycling_classics` | cycling_classics | points (regression) | 230.9 | N/A | Classics-specific, regression target — huge losses suggest scaling issues |
| Mar 2024 | `cycling_full_season` | cycling_full + attention | points | 99.8 | N/A | Full season model — attention variant reduced loss 3x vs base |
| Mar-Apr 2024 | `cycling_full_season_multi_sparse` | cycling_full | multi (4-class) | 1.59-2.31 | N/A | Switch to multi-class — no precision/recall tracked |
| Apr 2024 | `cycling_full_season_multi_sparse_only_dec` | cycling_full_good_profiles | multi | 1.23 | N/A | Decoder-only loss — best full_season variant |
| May 2024 | `cycling_multiclass_cnn` | 1d_cnn_multi_onto_good_profiles | multi | 1.17 | 0.618-1.0 | **First CNN image model** — profile images via Conv1D |
| Jun 2024 | `cycling_multiclass_cnn_v1/v2` | 1d_cnn_multi_onto_good_profiles | multi | 1.23 | N/A | CNN iterations — marginal improvement |
| Jun 2024 | `cycling_multiclass` | dense_multi | multi | 1.16 | 0.658 | **Best multi-class** — dense beats CNN, 55 runs of hyperopt |
| Jun 2024 | `np_binary` | dense_binary | binary | 0.303 | 0.259 | Quick binary test |
| Aug 2024 | `np_multiclass` | dense_multi | multi | 1.16 | 0.522 | 93 runs — big hyperopt sweep |
| Apr 2025 | `autoencoder` | autoencoder (pretrained enc/dec) | — | N/A | N/A | Pretrained image autoencoders saved |
| May-Jul 2025 | `autoencoder_multi` | autoencoder_multi | binary | 0.327 | **0.261** | **66 runs** — switched to binary with pretrained autoencoders |
| Jul 2025 | `autoencoder_binary_v2` | autoencoder_multi | binary | 0.327 | 0.198 | Best test AUC: **0.7415**, test recall: 0.579, test precision: 0.244 |
| Aug 2025 | `image_encoder_v1` | autoencoder_binary | binary | 0.211 | 0.094 | **Current model** — pretrained enc + focal loss |
| Jul 2025 | `modern_binary` | transformer | binary | N/A | N/A | 2 runs, no metrics — abandoned |
| Dec 2025 | `model_summary` | dense_multi | binary | 4.60 | 0.086 | **Two-stage training** — high losses, low precision |

### Key Findings

**1. Best performing model family: `autoencoder_binary_v2` (Jul 2025)**
- Best run: val_prec=0.198, val_rec=0.647, test_AUC=**0.7415**, test_rec=0.579, test_prec=0.244
- Config: batch=32, maxlen=15, enc_drop=0.397, activation=elu, threshold=0.173
- This is the best balance of precision and recall on the test set

**2. Multi-class was a dead end**
- All `multi` experiments (2024) had val_loss ~1.16-1.23 but precision was often 1.0 or 0.0 — the metric was broken (likely measuring something wrong with 4-class output)
- No test set evaluation was logged for any multi-class run
- Switching to binary in 2025 was the right call

**3. Regression (points) was a dead end**
- `cycling_classics` and `cycling_full_season` with `points` target had massive losses (100-970)
- No useful predictions came from these

**4. The two-stage training (Dec 2025, `model_summary`) regressed**
- val_loss jumped to 4.6-5.8 (vs 0.21-0.33 for best autoencoder runs)
- val_precision dropped to 0.074-0.086
- test_recall=0.85 looks good but test_precision=0.073 means it's predicting almost everyone as positive
- The focal loss + balanced subset may be fighting each other, or the masking bug is corrupting the loss

**5. CNN models didn't outperform dense**
- 1d_cnn_multi: val_loss=1.17 vs dense_multi: val_loss=1.16
- The extra complexity of Conv1D on profile images added nothing measurable
- The pretrained autoencoder approach (2025) was a better way to use images

**6. Transformer model was abandoned immediately**
- `modern_binary`: 2 runs, no metrics logged — likely crashed or produced garbage

**7. Logging is inconsistent**
- Many runs have params logged as `type=?` (missing model_type)
- Test metrics only appear in separate runs (not the same run as training metrics)
- No recall tracked in multi-class experiments
- Makes comparison unreliable

### What Actually Worked (Ranked)

| Rank | Model | Val Loss | Test AUC | Test Precision | Test Recall | Era |
|------|-------|----------|----------|----------------|-------------|-----|
| 1 | autoencoder_binary_v2 (best run) | 0.327 | **0.742** | **0.244** | 0.579 | Jul 2025 |
| 2 | autoencoder_multi (best run) | 0.327 | 0.731 | 0.249 | 0.479 | Jul 2025 |
| 3 | image_encoder_v1 (best run) | 0.211 | 0.705 | — | — | Aug 2025 |
| 4 | cycling_np_model (early) | 0.350 | — | 0.414* | — | Apr 2023 |
| 5 | model_summary (two-stage) | 4.600 | 0.605 | 0.073 | 0.852 | Dec 2025 |

*\*val precision only, no test set*

### Recommendations Based on Results

1. **Roll back to the `autoencoder_binary_v2` best config** — it has the best test AUC (0.742) and a usable precision/recall tradeoff. The two-stage training in `model_summary` made things worse.

2. **Fix the loss function issue first** — val_loss going from 0.33 → 4.6 between `autoencoder_binary_v2` and `model_summary` suggests something is fundamentally broken (likely the masking inconsistency flagged in the review).

3. **Standardize logging** — every training run should log: model_type, all hyperparams, train+val+test metrics in the SAME run. The split logging makes comparison nearly impossible.

4. **Drop multi-class** — binary (top-10 yes/no) consistently outperforms and the metrics are interpretable.

5. **Drop regression** — points prediction doesn't converge.

---

---

## Open Questions — Needs Investigation

### Preprocessing imputation: does it help or hurt?

The preprocessing pipeline imputes missing values rather than rejecting records. This keeps training set size up but introduces noise. **We don't know the performance impact.** Need ablation tests:

| What's imputed | How | % affected | Risk | Test needed |
|---------------|-----|-----------|------|-------------|
| `parcours_type` (p0, mg_rp4, NaN) | KNN on profile_score + vert_meters | ~10% of records (45k p0 + 16k mg_rp4 + 10k NaN = 72k/654k) | Low — features are highly correlated. KNN should assign correctly | Compare model with/without imputed parcours records |
| `profile_score` (NaN or ≤10) | DecisionTree on distance + vert_meters | ~6% | Low — strong correlation | Same ablation |
| `vert_meters` (NaN) | DecisionTree on distance + profile_score | ~6% | Low | Same ablation |
| `weight` (NaN) | Median (all get same value) | **20%** | **High** — 1 in 5 riders gets identical weight. Model sees weight in both encoder (16 rider features) and decoder (23 features). Median imputation adds no information, just noise | **Priority test:** train with vs without weight/height features entirely. If performance is same, these features are useless anyway |
| `height` (NaN) | Median | **20%** | Same as weight | Same test |
| `won_how` ("? - let us know!" → "not found") | Text mapping → OHE | 15% get `won_how_not=1` | Medium — `won_how` is dropped before sequencing, but OHE columns (`won_how_bunch`, `won_how_not`, etc.) may still be in features | **Check:** are `won_how_*` OHE columns actually used in encoder/decoder features? If not, this is a non-issue |

**Recommended approach:** don't change preprocessing imputation yet. Instead:
1. Add logging to count how many records get imputed per field per scrape
2. Run ablation tests after S8 (retrain baseline) to measure impact
3. If weight/height median imputation hurts, consider: (a) dropping those features, (b) using rider-specific imputation from historical data, or (c) flagging imputed records so the model can learn to ignore them

### `won_how` feature flow — is it even used?

Trace:
1. Scraper outputs raw PCS text: `"Sprint of large group"`, `"? - let us know!"`, `"0.5 km solo"` etc.
2. `preprocess_v2.py:377-397` maps to 5 categories: `bunch sprint`, `reduced sprint`, `solo`, `tt`, `not found`
3. `preprocess_v2.py:451` OHE creates: `won_how_bunch`, `won_how_not`, `won_how_reduced`, `won_how_solo`, `won_how_tt`
4. `sequences_image_encoder.py:104-106` includes `won_how_bunch`, `won_how_not`, `won_how_reduced`, `won_how_solo`, `won_how_tt` in encoder features
5. `sequences_image_encoder.py:162` drops the original `won_how` column

So **yes, the OHE columns ARE in the encoder** — 5 binary features. The `won_how_not` column (15% of records) is a noisy catch-all. Worth testing whether dropping all `won_how_*` features helps or hurts.

---

## Improvement Priority

### Phase 1: Cleanup & Safety (Low Risk)
- [ ] Remove all `ipdb` breakpoints
- [ ] Remove dead/commented code
- [ ] Remove no-op statements
- [ ] Replace bare `except: pass` with specific exception handling + logging
- [ ] Consolidate masking values to single constant
- [ ] Add logging instead of print statements

### Phase 2: Configuration & Reproducibility
- [ ] Make prediction race configurable (env var or CLI arg, not hardcoded CSV)
- [ ] Add global random seed setting
- [ ] Move MongoDB URI to environment variable
- [ ] Create a single config file for training hyperparameters
- [ ] Document which pipeline is active and deprecate/remove unused ones

### Phase 3: Data Pipeline Robustness
- [ ] Add feature count assertions at pipeline boundaries
- [ ] Replace magic index slicing with named feature groups
- [ ] Add explicit validation in `split()` for prediction mode
- [ ] Review rolling window calculations for leakage
- [ ] Fix the cumsum + rolling double-accumulation issue

### Phase 4: Performance
- [ ] Investigate removing `run_eagerly=True`
- [ ] Investigate re-enabling GPU/MPS support
- [ ] Profile sequence generation (currently processes one rider at a time with MongoDB queries)

### Phase 5: Architecture
- [ ] Remove unused model files or clearly mark as experimental
- [ ] Unify sequence generators into one configurable version
- [ ] Add proper test suite
- [ ] Consider replacing MongoDB image storage with local file cache for training
