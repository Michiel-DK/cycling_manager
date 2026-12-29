# Cycling Manager — Improvement Roadmap & Sprint Backlog

> **Historical document, written in April 2026 (last updated 2026-04-21). Kept as a record; not a current plan.**

> Last updated: 2026-04-21 (S1+S12 done) · MLflow: http://localhost:5050 · MongoDB: localhost:27017
> Active pipeline: `train_two_stage_final.py` → `train_image_encoder.py` → `CyclingModel` (image_encoder_base.py)
> Best model: `autoencoder_binary_v2` Jul 2025 — test AUC 0.742, test precision 0.244, test recall 0.579
> Full code review → `REVIEW.md` · MLflow analysis → `REVIEW.md#mlflow-experiment-analysis`

---

## Recently completed

| Sprint | What shipped |
|--------|-------------|
| **S9** | Training strategy overhaul: top-25 target, masked BCE (fixed -1000 leak in sequencing), focal loss re-enabled, position-based sample weights (pos1=26x), params now actually passed to CyclingModel (were ignored before), git hash in MLflow. S9-run1 AUC 0.643, run2 AUC 0.627. PR #57-59. Apr 2026. |
| **S8b** | Fixed per-feature normalization (was global — all 33 features shared one mean/variance). Removed dead `adjusted_points`. PR #56. Apr 2026. |
| **S18** | Image scraping + encoding for 2025 races. 396 profiles (77%), 386 finish (75%) — consistent with other years. Raw + encoded MongoDB collections updated. Apr 2026. |
| **S19** | Fixed sequencing: removed dead code + O(n log n)→O(n) sort in mongodb.py, length mismatch now skips rider, drop tracking with summary, fixed decoder comparison bug (`!=` self). Documented image modes in CLAUDE.md. PR #54. Apr 2026. |
| **S4** | Named feature groups in params.py (ENCODER_RIDER/RESULT/RACE, DECODER_RIDER/RACE). Replaced magic indices `[:16]`, `[16:20]`, `[20:]` with computed boundaries. Shape assertions in model + sequences. PR #52. Apr 2026. |
| **S5** | Fixed 4 preprocessing bugs: pred flow moved before imputation, birth_year NaN-safe lambda, OHE index alignment, big_classics comma verified. 18 tests. PR #51. Apr 2026. |
| **S6** | Rolling window audit: `.shift(1)` prevents same-race leakage ✅, `.rolling('500d').sum()` without `.cumsum()` ✅, encoder dates strictly before tour ✅. No code changes needed. 6 tests. PR #53. Apr 2026. |
| **S2** | Unified masking value: `MASK_VALUE = -9999.` in params.py, replaced 27 occurrences of `-1000` across 5 files. Root cause fix for val_loss regression. PR #47. Apr 2026. |
| **S3** | Config + reproducibility: MongoDB URI → env var (5 locations), prediction CSV → env var, `set_global_seed(seed=42)`. PR #48. Apr 2026. |
| **S14** | Refactored scraper: `pcs_selectors.py` + `scraper_new.py` + cloudscraper. Fixed PCS selectors + time formats (TTT/ITT/bonus). Vuelta 2025 complete (21/21 stages). DB: 663k records, 2025 to Oct 19. PR #44-#46, #49-#50. Apr 2026. |
| **S13** | Scraper validation layer: normalize + validate_and_report + dedup + image sync. 24 tests. PR #43, #49. Apr 2026. |
| **S1 + S12** | Removed ipdb breakpoints from 9 files, dead code. Scraper test suite: 5 fixtures + 26 tests. `CLAUDE.md`, `REVIEW.md`, `improvements.md`. PR #42. Apr 2026. |

---

## 1. Pipeline Cleanup & Safety

> Most important — the codebase has production-breaking debug artifacts and silent error swallowing that make training unreliable. These are all low-risk, high-impact fixes.

---

### S1 — Remove debug breakpoints & dead code · ~2h ✅ done (PR #42)

> **Why:** `import ipdb;ipdb.set_trace()` calls will **hang** any automated or background training run. There are 15+ scattered across the active pipeline. The commented-out code blocks (200+ lines in `train_image_encoder.py` alone) obscure the actual logic.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S1-1 | **Remove all `ipdb` breakpoints from active pipeline** | 9 active files | 30 min | ✅ PR #42 |
| S1-2 | **Remove dead/commented code blocks** — 50-line block in train_image_encoder.py, no-ops | `train_image_encoder.py`, `preprocess_v2.py` | 30 min | ✅ PR #42 |
| S1-3 | **Replace bare `except: pass`** — ipdb.post_mortem → traceback.print_exc() | `train_image_encoder.py`, scraper files | 30 min | ✅ PR #42 |
| S1-4 | **Add `logging` module** — replace `print()` + `colored.stylize()` with standard Python logging | All active pipeline files | 30 min | ⬜ |

---

### S2 — Fix masking value inconsistency · ~3h ✅ done (PR #47)

> **Why:** This is likely the root cause of the val_loss regression from 0.33 → 4.6 in the two-stage training. The model uses `Masking(mask_value=-1000.)` in layers, but tensor padding fills with `-9999.`. The focal loss function and custom metrics each check different mask values. Result: the model tries to learn on padding tokens, corrupting gradients.
>
> **Current state:**
> - Sequence padding: `to_tensor(default_value=-9999.)` and `pad_sequences(..., value=-9999.)`
> - Model masking layer: `Masking(mask_value=-1000.)`
> - Target masking in loss: checks `-1000.` in `MaskedRecall`/`MaskedPrecision`
> - Result encoding: `result == 0` maps to `-1000.` (in `change_bin_binary`)
> - Balanced subset check: `y_train_flat != -1000.0`
>
> **Fix:** unify to a single `MASK_VALUE` constant used everywhere.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S2-1 | **Define `MASK_VALUE = -9999.`** | `params.py` | 10 min | ✅ PR #47 |
| S2-2 | **Update model masking layers** | `image_encoder_base.py` | 30 min | ✅ PR #47 |
| S2-3 | **Update custom metrics** | `model_img_utils.py` | 30 min | ✅ PR #47 |
| S2-4 | **Update target encoding** | `preprocess_v2.py` | 20 min | ✅ PR #47 |
| S2-5 | **Update balanced subset logic** | `train_image_encoder.py` | 15 min | ✅ PR #47 |
| S2-6 | **Verify end-to-end** — run `--quick-test` and confirm loss is in expected range | — | 30 min | ⬜ |

> **Implementation order:** S2-1 → S2-4 (preprocessing) → S2-2 + S2-3 (model) → S2-5 (training) → S2-6 (verify)

---

### S3 — Configuration & reproducibility · ~2h (partially done, PR #48)

> **Why:** Training parameters are scattered across 3 files with no single config. MongoDB URI is hardcoded. No random seeds means runs aren't reproducible. The prediction CSV is hardcoded to `vuelta_2025_pred_2108.csv`.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S3-1 | **Move MongoDB URI to env var** | `mongodb.py`, `preprocess_v2.py`, `db_checks.py` | 15 min | ✅ PR #48 |
| S3-2 | **Make prediction CSV configurable** | `preprocess_v2.py` | 20 min | ✅ PR #48 |
| S3-3 | **Add global random seed function** | `train_image_encoder.py` | 15 min | ✅ PR #48 |
| S3-4 | **Suppress pandas SettingWithCopyWarning properly** | `preprocess_v2.py` | 30 min | ⬜ |
| S3-5 | **Consolidate MLflow logging** — single run for train+val+test | `train_image_encoder.py`, `registry_2.py` | 30 min | ⬜ |

---

## 2. Data Pipeline Robustness

> Ensure feature counts, splits, and performance calculations are correct before retraining.

---

### S4 — Feature count validation & named feature groups · ~3h

> **Why:** The encoder splits features at hardcoded indices `[:16]`, `[16:20]`, `[20:]` (`image_encoder_base.py:167-169`). If the sequence generator changes feature order or count, the model silently processes wrong features. Multiple `import ipdb; ipdb.set_trace()` guards with `if shape[-1] < 33` confirm this has been a problem before.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S4-1 | **Define feature group constants** — named lists in `params.py`: `ENCODER_RIDER_FEATURES`, `ENCODER_RESULT_FEATURES`, `ENCODER_RACE_FEATURES`, `DECODER_RIDER_FEATURES`, `DECODER_RACE_FEATURES` | `params.py` | 30 min | ⬜ |
| S4-2 | **Add assertions in sequence generation** — verify output feature count matches expected constants before returning tensors | `sequences_image_encoder.py` | 30 min | ⬜ |
| S4-3 | **Replace magic indices in model** — use `len(ENCODER_RIDER_FEATURES)` etc. instead of hardcoded `16`, `20` | `image_encoder_base.py` | 30 min | ⬜ |
| S4-4 | **Add shape validation in `CyclingModel.__init__`** — assert input shapes match expected feature counts, fail fast with clear error | `image_encoder_base.py` | 30 min | ⬜ |

---

### S5 — Preprocessing bugs + prediction mode fix · ~3h

> **Preprocessing deep-dive (Apr 2026)** found 4 real bugs:
>
> **1. Missing comma in `big_classics` list (line 313)** — `'gent-wevelgem'` and `'ronde-van-vlaanderen'` are concatenated into one string `'gent-wevelgemronde-van-vlaanderen'`. Neither race ever matches for `cl_binary`. Silent bug since the list was written.
>
> **2. `pred=True` flow is broken (line 420-428)** — prediction data gets concatenated AFTER imputation. `pred_df` skips `vert_meters()`, `profile_score()`, `parcours_type()` imputation entirely. Also `pred_df['won_how'] = 0` sets integer, but `won_how()` mapping expects strings.
>
> **3. `birth_year` conversion logic is inverted (line 439-441)** — after S13 normalization (which converts ages to birth years), all values are 4+ digits. The lambda `if len(str(x))>=4: current_year - x` now converts ALL values to age. Before S13 this worked because old data had mixed formats. Now it's broken.
>
> **4. OHE concat without index alignment (line 451-455)** — `won_df` from `OneHotEncoder` has fresh 0-based index, but `merged` may have a non-default index after drops. `pd.concat` misaligns rows silently.
>
> **Note:** `split()` uses `iloc[-1:]` for test, `iloc[-4:-1]` for val — this is **intentional**. Most recent tour = test, previous 3 = val, rest = train. This naturally rotates as new tours are scraped. No change needed.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S5-1 | **Fix missing comma in `big_classics`** — add comma between `'gent-wevelgem'` and `'ronde-van-vlaanderen'` | `preprocess_v2.py:313` | 5 min | ⬜ |
| S5-2 | **Fix prediction flow** — move `pred_df` concat BEFORE imputation calls so prediction data gets imputed. Fix `pred_df['won_how'] = 0` → `pred_df['won_how'] = np.nan` | `preprocess_v2.py:420-428` | 30 min | ⬜ |
| S5-3 | **Fix `birth_year` conversion** — after S13 normalization, all values are birth years (4 digits). Remove the `len(str(x))>=4` conversion entirely — just compute age as `current_year - birth_year` for all rows. Handle NaN | `preprocess_v2.py:439-441` | 15 min | ⬜ |
| S5-4 | **Fix OHE index alignment** — reset `merged` index before OHE concat: `merged = merged.reset_index(drop=True)` before `pd.concat([merged, won_df], axis=1)` | `preprocess_v2.py:451-455` | 5 min | ⬜ |
| S5-5 | **Add `split()` docstring** — document that iloc-based split is intentional: most recent tour = test, previous 3 = val | `preprocess_v2.py:485-520` | 10 min | ⬜ |
| S5-6 | **Add preprocessing test** — test that `big_classics` list has correct entries, OHE alignment is correct, birth_year conversion handles both formats | `tests/test_preprocessing.py` | 30 min | ⬜ |

---

### S6 — Rolling window & performance calculation audit · ~2h

> **Why:** In `sequences_combo.py:61`, cumulative features use `.rolling('365d').sum()` followed by `.cumsum()` — this double-accumulates. In `sequences_image_encoder.py:115-123`, `.shift(1)` prevents same-race leakage but the 500d window can still include races that overlap with the prediction target window.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S6-1 | **Audit cumsum + rolling interaction** — determine if `sequences_combo.py:61` is a bug or intentional. Write a test with known data to verify the output | `sequences_combo.py` | 30 min | ⬜ |
| S6-2 | **Verify no future leakage in rolling windows** — for each rider's encoder sequence, confirm all dates < tour_start | `sequences_image_encoder.py` | 30 min | ⬜ |
| S6-3 | **Add temporal assertions** — in sequence generation, assert `max(encoder_dates) < min(decoder_dates)` for every rider | `sequences_image_encoder.py` | 30 min | ⬜ |

---

## 3. Model & Training Improvements

> Only after pipeline is clean and validated.

---

### S7 — Re-enable GPU/graph mode · DEFERRED

> **Decision (Apr 2026):** Skip. M1 Mac MPS support in TF 2.10 causes Metal shader crashes. With LSTMs + small batch (16-32), GPU benefit is marginal. Bottleneck is MongoDB I/O, not model.fit(). Keep `run_eagerly=True`. Revisit after TF upgrade.

---

### S8 — Retrain baseline with all fixes · ~3h

> **Why:** 12 sprints of fixes merged. Train with fixed masking, fixed preprocessing, fresh data (663k records, Vuelta 2025), images (75-77%), cleaned sequencing.
>
> **Target:** beat `autoencoder_binary_v2` (Jul 2025) — test AUC 0.742, precision 0.244, recall 0.579.
>
> **New MLflow experiment:** `baseline_after_fixes` — clean slate, separate from old experiments.
>
> **Bug found during first training run:** `FindBestThreshold.on_epoch_end` crashed — `precision_recall_curve` got multiclass error because `y_val_np` (batch, 21, 1) wasn't flattened before mask filtering. Fixed: flatten both y_val and y_pred, then filter. Guard against empty/single-class data. (Fix on PR #55.)
>
> **Pre-training investigation findings (Apr 2026):**
>
> **1. Normalization is broken — `MaskAwareNormalization.adapt()` computes GLOBAL mean/variance**
> The `adapt()` method does `tf.boolean_mask(data, mask)` which flattens the 3D tensor `(batch, timesteps, features)` into 1D before computing mean/variance. Result: ALL features share a single mean/variance. Weight (50-90) and profile_score (4-483) get the same normalization — useless. **Fix needed: compute per-feature (axis=0 per feature dimension) statistics.**
>
> **2. `adjusted_points` is dead** — computed in `preprocess_v2.py:437` as `points * profile_score * startlist_quality` but never used in the active sequence generator. Can be removed.
>
> **3. `won_how` OHE: 5 binary features, 18% is `won_how_not` (noise)** — keep for now, test removing in S20 ablation if model underperforms. Impact is 5 of 33 features.
>
> **Prediction artifacts** (must match S3 bucket format):
> - `{tour}_3_full_{timestamp}.txt` — full probability per stage per rider
> - `{tour}_3_counts_{timestamp}.txt` — top rider appearance counts
> - `{tour}_means_3_{timestamp}.txt` — mean probability per rider

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S8-1 | **Create MLflow experiment `baseline_after_fixes`** | env | 5 min | ⬜ |
| S8-2 | **Run single-stage training** — binary, batch=32, maxlen=15, elu, 2020-2025, enc_drop=0.3. Log ALL metrics (train+val+test) in ONE MLflow run | `train_image_encoder.py` | 2 h | ⬜ |
| S8-3 | **Verify prediction artifacts** — `_3_full`, `_3_counts`, `_means_3` files saved + logged to MLflow. Top-20 predictions make sense? | — | 15 min | ⬜ |
| S8-3 | **Compare with pre-fix best** — test AUC should be ≥ 0.742. If worse, the masking fix changed the loss landscape and thresholds need recalibration | — | 30 min | �� |

---

### S8b — Fix MaskAwareNormalization (do BEFORE S8 training) · ~30min

> **Critical bug:** `MaskAwareNormalization.adapt()` computes a single global mean/variance across ALL features instead of per-feature. `tf.boolean_mask(data, mask)` flattens the 3D tensor before statistics. Weight (50-90), profile_score (4-483), distance (4-288) all get the same normalization.
>
> **Fix:** Replace global `tf.reduce_mean` with per-feature computation. The adapt should compute `(n_features,)` shaped mean and variance, not scalars.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S8b-1 | **Fix `adapt()` per-feature statistics** | `model_img_utils.py` | 20 min | ✅ PR #56 |
| S8b-2 | **Remove `adjusted_points`** | `preprocess_v2.py` | 5 min | ✅ PR #56 |

---

### S9 — Training strategy overhaul · ~4h

> **S8 results (Apr 2026):** Both single-stage (AUC 0.500) and two-stage (AUC 0.629) failed to beat old baseline (AUC 0.742). Model collapsed after epoch 10 — val_loss went to 0.01, recall dropped to 0, model learned to predict "nobody wins."
>
> **Root cause analysis:** We stacked too many techniques: focal loss + class weights + stratified batching + warmup LR + low regularization (0.02). The old best model used **NONE of these** — just plain BCE with **heavy regularization** (encoder=0.36, decoder=0.27). That naturally prevented collapse.
>
> **Old best config (AUC 0.742, `autoencoder_binary_v2`):**
> ```
> activation=relu, batch=16, adam_beta1=0.905, adam_beta2=0.984
> encoder_dropout=0.385, encoder_reg=0.364, decoder_dropout=0.255, decoder_reg=0.268
> es_patience=7, lr_patience=3, threshold=0.13, moving_avg=30
> NO focal loss, NO class weights, NO stratified batching, NO warmup LR
> Loss: plain BinaryCrossentropy
> ```
>
> **Target formulation options:**
>
> | Option | Target | Classes | Imbalance | Use case |
> |--------|--------|---------|-----------|----------|
> | Binary top-10 | result < 11 → 1, else → 0 | 2 | ~5% positive | Current — who finishes top 10? |
> | Binary top-25 | result < 26 → 1, else → 0 | 2 | ~14% positive | Less imbalanced — who gets points? |
> | Ordinal | 1-10→3, 11-25→2, 26-50→1, 50+→0 | 4 | More balanced | Rank bracket prediction |
> | Regression (points) | Position → points mapping | Continuous | N/A | Direct points prediction |
>
> **Key insight on top riders:** The encoder LSTM sees each rider's history (last 15 races: results, points, terrain performance). A rider who won 10 of their last 15 races will have very different encoder features than a domestique. The model SHOULD learn this — but only if it doesn't collapse to "predict all negative." Heavy regularization prevents collapse.
>
> **TF tools for imbalanced data:**
>
> | Tool | What | Used in old best? |
> |------|------|-------------------|
> | `BinaryCrossentropy` | Standard loss | **Yes** — this is what worked |
> | `class_weight` in `model.fit()` | Multiply loss for rare class | No |
> | Focal loss (gamma, alpha) | Down-weight easy negatives | No |
> | Stratified batching | Guarantee positives per batch | No |
> | `EarlyStopping` on `val_recall` | Stop when model collapses | No (used val_loss) |
> | `tf.keras.metrics.AUC` | Track AUC during training | No |
> | Threshold tuning post-training | Optimize decision boundary | Yes (FindBestThreshold) |
> | Heavy L1 regularization | Prevent overfit to majority class | **Yes** — 0.27-0.36 |

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S9-1 | **Top-25 binary target + position-based loss weighting** — change `change_bin_binary` threshold from 11 to 26 (top-25 = 1, else = 0). Add `sample_weight` based on actual finishing position: pos 1 → weight 25, pos 25 → weight 1, pos 26+ → weight 1. Old best config: relu, batch=16, BCE (no focal), enc_reg=0.36, dec_reg=0.27, no stratified, no warmup | `preprocess_v2.py`, `train_image_encoder.py`, `train_baseline.py` | 1 h code + 3 h train | ⬜ |
| S9-2 | **Early stop on val_recall** — add custom callback: if val_recall == 0 for 3 consecutive epochs, stop training. Catches collapse before wasting compute | `model_img_utils.py` or `train_image_encoder.py` | 20 min | ⬜ |
| S9-3 | **Compare with S8 results** — AUC, precision, recall, confusion matrix, top-rider predictions. Does top-25 + weighting produce useful rankings? | MLflow | 30 min | ⬜ |
| S9-4 | **If results good: try ordinal variant** — classes 1-5→3, 6-10→2, 11-25→1, 25+→0 with class_weight={0:1, 1:3, 2:5, 3:10}. More granularity on where in top-25 a rider lands | `preprocess_v2.py`, `train_baseline.py` | 3 h | ⬜ |

---

## 4. Scraper Reliability & Validation

> The scraper is the entry point for all data. It breaks frequently because ProcyclingStats changes their HTML, and there's zero validation between scraping and MongoDB insertion. Bad data silently enters the training pipeline.
>
> **Production scraper:** `scraper_tabular2025.py` — its `run_scraper()` output matches the DB schema exactly (23 fields). This is the one to keep.
>
> **Production DB:** `tabular_production_fixed` (654,119 docs, 2017-2025). Schema:
> ```
> name, year, date, race_ref, race_name, result, weight, height, birth_year,
> points, href, arrival, team, time_spent, time_to_first, distance,
> parcours_type, profile_score, vert_meters, startlist_quality, won_how,
> img_url, db_ref
> ```
>
> **Known data quality issues from MongoDB audit (Apr 2026):**
>
> | Issue | Scope | Root cause |
> |-------|-------|------------|
> | `birth_year` format inconsistent | Pre-2020: actual year as float (`1993.0`). Post-2020: age as string (`"24"`) | Scraper versions extract different fields from PCS rider profile |
> | `parcours_type = "mg_rp4"` | 16,484 records — **all 2025 data** | New PCS parcours class; scraper passes it through raw, `preprocess_v2.py` replaces with NaN |
> | `parcours_type = "p0"` (unknown) | 45,741 records across all years | Silent parsing failure — scraper returns `p0` when selector finds nothing |
> | `won_how = "? - let us know!"` | 95,530 records (15% of all data) | PCS placeholder text passed through unchanged |
> | `won_how = nan` | 25,161 records | Selector failure |
> | `weight/height = NaN` | ~20% of records | Rider profile page changed selectors; `split_span[1][:2]` silently fails |
> | Duplicates by `db_ref` | Records appearing 4x (e.g. `alexander-hajek...stage-3`) | No dedup at insert time |
> | Image coverage gap | 2024 tabular has img_urls not found in image collections | Image scraper and tabular scraper run independently, not synced |
> | `profile_score = 0` | 674 records in 10k sample (6.7%) | Scraper returns 0 when PCS shows no score; should be NaN |

---

### S12 — Scraper test suite · ~4h ✅ done (PR #42)

> **Why:** There are **zero tests** for the scraper. `scraper_tabular2025.py` uses fragile CSS selectors (`startlist_v4`, `time ar`, `age hide`, `cu600`, `rdr-info-cont`, `infolist`). When PCS changes any of these, the scraper silently returns `np.nan` values or crashes with `ipdb.set_trace()`. We need tests that catch breakage BEFORE data enters MongoDB.
>
> **Approach:** Save real HTML snapshots from ProcyclingStats as fixtures. Parse them with the existing `scraper_tabular2025.py` functions. Assert expected output matches the 23-field production schema. When PCS changes, update fixtures — the tests tell you exactly what broke.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S12-1 | **Capture HTML fixtures** — 5 pages: startlist, stage, one-day, rider profile, TTT | `tests/fixtures/` | 30 min | ✅ PR #42 |
| S12-2 | **Test `scrape_participants()`** — 3 tests | `tests/test_scraper.py` | 30 min | ✅ PR #42 |
| S12-3 | **Test `scrape_race_riders()`** — 5 tests | `tests/test_scraper.py` | 30 min | ✅ PR #42 |
| S12-4 | **Test `scrape_race_profile()`** — 6 tests | `tests/test_scraper.py` | 30 min | ✅ PR #42 |
| S12-5 | **Test `scrape_rider_profile()`** — 3 tests | `tests/test_scraper.py` | 20 min | ✅ PR #42 |
| S12-6 | **Test `scrape_ttt()`** — 2 tests | `tests/test_scraper.py` | 20 min | ✅ PR #42 |
| S12-7 | **Test `clean_df()`** — 4 tests | `tests/test_scraper.py` | 20 min | ✅ PR #42 |
| S12-8 | **Test `run_scraper()` end-to-end** — 3 schema tests | `tests/test_scraper.py` | 30 min | ✅ PR #42 |

> **Implementation order:** S12-1 first (fixtures), then S12-2 through S12-8 in any order. Run `pytest tests/test_scraper.py -v`.

---

### S13 — Scraper data validation layer · ~4h ✅ done (PR #43, #49)

> **Why:** Currently `run_scraper()` → `collection.insert_many()` with no checks. The preprocessing pipeline (`preprocess_v2.py`) already handles most data quality issues via imputation — KNN for parcours, DecisionTree for profile_score/vert_meters, median for weight/height. This imputation is reasonable and keeps training set size up.
>
> **The validation layer is NOT about rejecting records** — it's about:
> 1. **Normalizing** formats at scraper level so preprocessing imputation works correctly
> 2. **Deduplicating** before insert (preprocessing `drop_duplicates()` misses records that differ in only one column)
> 3. **Reporting** scraper health so you know when selectors break (instead of discovering it months later via bad model performance)
> 4. **Image sync** so riders don't silently drop from training due to missing images
>
> **What preprocessing already handles well (don't duplicate):**
> - `parcours_type` p0/mg_rp4/NaN → KNN imputation on profile_score + vert_meters (~10% of records)
> - `profile_score` 0/NaN → DecisionTree on distance + vert_meters (~6%)
> - `vert_meters` NaN → DecisionTree (~6%)
> - `weight/height` NaN → median imputation (~20% — **needs ablation test in S8, see REVIEW.md**)
> - `won_how` "? - let us know!" → maps to `'not found'` → OHE `won_how_not` column
>
> **Current flow:**
> ```
> scrape_races() → clean_df() → run_scraper() → insert_many(df.to_dict('records'))
> ```
> **Proposed flow:**
> ```
> scrape_races() → clean_df() → run_scraper() → normalize() → dedup() → report() → insert_many()
> ```

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S13-1 | **Normalize at scraper level** | `scraper/validation.py` | 30 min | ✅ PR #43 |
| S13-2 | **Build `validate_and_report(df)`** | `scraper/validation.py` | 45 min | ✅ PR #43 |
| S13-3 | **Duplicate detection at insert time** | `scraper/db_checks.py` | 30 min | ✅ PR #43 |
| S13-4 | **Image sync check** | `scraper/db_checks.py` | 30 min | ✅ PR #43 |
| S13-5 | **`--dry-run` flag** | `scraper/scraper_tabular2025.py` | 15 min | ✅ PR #44 |
| S13-6 | **Tests for validation** — 24 tests | `tests/test_validation.py` | 30 min | ✅ PR #43 |

---

### S14 — Refactor scraper: separate parsing from orchestration · ~5h

> **Why:** The scraper keeps breaking because PCS changes their HTML. Every time, we patch selectors inside a 800-line file mixed with CLI logic, DB calls, and validation. The fix is to **separate what changes (HTML parsing) from what doesn't (everything else)**.
>
> **Architecture after S14:**
> ```
> scraper/
>   utils.py              ← shared: cloudscraper session, make_request() (STABLE)
>   validation.py         ← shared: normalize, validate_and_report() (STABLE)
>   db_checks.py          ← shared: dedup_against_db, check_image_sync (STABLE)
>   pcs_selectors.py      ← PCS HTML parsing — THE ONLY FILE THAT CHANGES when PCS updates
>   scraper.py            ← CLI + orchestration: get_races, scrape_and_insert (STABLE)
>   scraper_img.py        ← image scraping (separate concern)
> ```
>
> When PCS changes their site again, you update **only `pcs_selectors.py`**. Everything else stays untouched.
>
> **Already done (PR #44, #45):** CLI with `--tour`/`--race`/`--from-csv` modes, cloudscraper, validation gate, new PCS selectors for `scrape_race_riders` and `scrape_race_profile`. Still broken: `scrape_performance` (rider profile page `rdr-info-cont` gone) and `scrape_rider_profile` (same).

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S14-1 | **Create `pcs_selectors.py`** — extract all PCS HTML parsing into pure functions: `parse_startlist(soup)`, `parse_rider_profile(soup)`, `parse_rider_season(soup, rider, year)`, `parse_race_results(soup)`, `parse_race_metadata(soup)`, `parse_ttt_results(soup)`. Each returns clean dicts/DataFrames. No DB calls, no HTTP, no validation. Fix `parse_rider_profile` and `parse_rider_season` for new PCS layout (no more `rdr-info-cont`, weight/height now in `div.bold.mr5`) | `scraper/pcs_selectors.py` | 1.5 h | ⬜ |
| S14-2 | **Create `scraper_new.py`** — CLI + orchestration importing from pcs_selectors | `scraper/scraper_new.py` | 1 h | ✅ PR #46 |
| S14-3 | **Archive old scraper files** — move old files to `archive/scraper/` | `archive/scraper/` | 10 min | ⬜ |
| S14-4 | **Update imports** — point to new scraper module | All importing files | 15 min | ⬜ |
| S14-5 | **Update tests** — import from `pcs_selectors`, add rider_info + rider_season tests | `tests/test_scraper.py` | 30 min | ⬜ |
| S14-6 | **Scrape missing data** — Vuelta 2025 + late 2025 season. Tabular ✅ running. Images + encoding still needed | — | 1 h | ⏳ |

> **DB gap (as of 2026-04-21):** 2025 data stops at Aug 17. Missing: Vuelta 2025 (entire race), all races from late Aug 2025 through present. TDF 2025 and Giro 2025 are complete.
>
> **Broken selectors found during testing:**
> - `rdr-info-cont` → gone. Weight now in `div.bold.mr5` with text "Weight:", value in next sibling
> - `data-main="0"` / `data-main="1"` for stage/one-day race detection on rider season page → needs verification
> - Rider season results table structure may have changed (same redesign as race results)
>
> **CLI usage after S14:**
> ```bash
> python -m cycling_manager.scraper.scraper --tour vuelta-a-espana --year 2025 --dry-run
> python -m cycling_manager.scraper.scraper --tour vuelta-a-espana --year 2025
> python -m cycling_manager.scraper.scraper --race race/paris-roubaix/2026/result
> python -m cycling_manager.scraper.scraper --from-csv races.csv
> ```

---

### S15 — Scraper monitoring & alerting · ~1.5h (after S12-S14)

> **Why:** Even with tests and validation, PCS can change anytime. A smoke test that runs before each scrape session catches breakage early. The post-scrape report catches data quality issues before they enter the training pipeline.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S15-1 | **`scraper_health_check.py`** — fetch one known recent race page + one rider profile, run all parsers, assert non-empty results and valid types. Exit code 1 if anything fails. Print which selectors broke. Run before every scrape session | `scraper/scraper_health_check.py` | 30 min | ⬜ |
| S15-2 | **Post-scrape stats report** — after scraping, print: N races scraped, N riders, NaN rate per column (flag if > 5% for required fields), N duplicates found, N records with `parcours_type` not in `['p1'-'p5']`, N records with `won_how` = PCS placeholder, image sync status | `scraper/validation.py` | 30 min | ⬜ |
| S15-3 | **DB data quality snapshot** — one-off script to audit current `tabular_production_fixed`: year distribution, NaN rates, duplicate count, parcours_type distribution, birth_year format by year. Saves report to `data/db_quality_report.txt`. Re-run after each major scrape to track improvement | `scripts/audit_db_quality.py` | 30 min | ⬜ |

---

## 5. Codebase Architecture

> Clean up after pipeline and scraper are stable.

---

### S16 — Remove unused model variants · ~1h

> **Why:** 4 model files, 3 sequence generators, 5 training scripts — only one pipeline is active. The unused code confuses anyone reading the repo and risks accidental imports.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S10-1 | **Archive unused models** — move `model_combo.py`, `model_full_season_v5.py`, `modern_cycling_model.py` to `archive/` | `models/` | 15 min | ⬜ |
| S10-2 | **Archive unused sequence generators** — move `sequences_combo.py`, `sequences_combo_v2.py`, `sequences_full_season.py` to `archive/` | `sequence/` | 15 min | ⬜ |
| S10-3 | **Archive unused training scripts** — move `train_combo_multi.py`, `train_combo_multi_v2.py`, `train_full_season_v5.py`, `train_classics.py`, `train_modern.py` to `archive/` | `main/` | 15 min | ⬜ |
| S10-4 | **Clean up root scripts** — assess `find_optimal_threshold.py`, `rerun_predictions.py`, `retrain_with_mlflow_params.py` — keep or archive | root | 15 min | ⬜ |

---

### S17 — Duplicate function cleanup · ~1h

> **Why:** `get_top_riders()` exists in both `utils.py` and `predict.py`. `get_all_json()` exists in both `preprocess.py` and `preprocess_v2.py`. Duplicates drift apart over time.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S11-1 | **Consolidate `get_top_riders()`** — keep one version in `utils.py`, remove from `predict.py` | `utils.py`, `predict.py` | 20 min | ⬜ |
| S11-2 | **Consolidate `get_all_json()`** — keep one version in `preprocess_v2.py` (the active one), remove from `preprocess.py` | `preprocess.py`, `preprocess_v2.py` | 20 min | ⬜ |
| S11-3 | **Remove `preprocess.py`** — `preprocess_v2.py` is the active version. Check no imports reference the old one | `preprocessing/` | 20 min | ⬜ |

---

## 5. Image Pipeline & Sequencing Efficiency

> Deep-dive analysis (Apr 2026) of the full image flow: scrape → preprocess → encode → sequence → model.
>
> **Current image pipeline:**
> ```
> PCS → scraper_img.py → local JPG files
>   → preproc_imgs.py → raw_profiles_images / raw_finish_images (BSON binary in MongoDB)
>   → encode_images_to_mongo.py → encoded_profiles_100 / encoded_finish_100 (100-dim vectors)
>   → sequences_image_encoder.py → fetches per rider, pads, converts to tensors
>   → image_encoder_base.py → TimeDistributed(pretrained_encoder) → Dense(48/32) → 16-dim
> ```
>
> **Autoencoder architecture:** Conv2D (128×128×1 → 100-dim latent via 3 conv layers + flatten + dense). Trained with BCE on binary-thresholded elevation profiles. Frozen by default in the main model.
>
> **Key findings from deep-dive:**
> - Image preprocessing uses HSV green masking → Otsu thresholding → (128,128) binary image
> - Sequencing processes riders one-by-one (parallel was tried but slower — MongoDB pool contention)
> - `get_array_mongo_db` has dead code (duplicate condition) and O(n log n) sorting where O(n) suffices
> - Length mismatch between image/numerical features warns but doesn't stop → potential shape misalignment
> - Dropped sequences (NaN, empty encoder) are untracked — could lose training data silently
> - Encoded vs raw mode controlled by env var, model layers adapt via TimeDistributed

---

### S18 — Image scraping + encoding for new races · ~2h

> **Why:** Vuelta scrape added ~9,300 tabular records but image sync shows **0% coverage** for new races. Records without images are silently dropped at `preprocess_v2.py:474-478`.

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S18-1 | **Scrape images** | `scraper/scraper_img.py` | 30 min | ✅ |
| S18-2 | **Load raw images to MongoDB** | `autoencoder/preproc_imgs.py` | 15 min | ⬜ |
| S18-3 | **Encode images** via pretrained autoencoders → `encoded_*_100` collections | `scripts/encode_images_to_mongo.py` | 30 min | ⬜ |
| S18-4 | **Verify coverage** — `check_image_sync()` for all new races | — | 10 min | ⬜ |

---

### S19 — Fix sequencing issues · ~3h

> **Issues found:**
> 1. `get_array_mongo_db` dead code (duplicate `elif 'encoded'` condition) + O(n log n) sort
> 2. Length mismatch between encoder numerical/image features warns but continues (shape misalignment risk)
> 3. Silently dropped sequences untracked (NaN, empty encoder)
> 4. Sequential MongoDB processing — bulk prefetch could help
> 5. Encoded vs raw mode undocumented

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S19-1 | **Fix dead code + sorting in `get_array_mongo_db`** — remove duplicate condition, O(n) dict lookup | `mongodb.py` | 20 min | ⬜ |
| S19-2 | **Make length mismatch an error** — skip rider, don't use misaligned data | `sequences_image_encoder.py` | 15 min | ⬜ |
| S19-3 | **Track dropped sequences** — count + log skipped riders, print summary | `sequences_image_encoder.py` | 20 min | ⬜ |
| S19-4 | **Bulk prefetch images** — collect all img_urls before rider loop, one batch query | `sequences_image_encoder.py`, `mongodb.py` | 1 h | ⬜ |
| S19-5 | **Document image pipeline modes** | `CLAUDE.md` | 15 min | ⬜ |

---

### S22 — Fix duplicate-date sequence mismatch · ~2h

> **Root cause found (Apr 2026):** 486 riders (16%) are skipped during sequencing due to shape mismatch between encoder numerical (15 timesteps) and encoder images (14 timesteps). This is NOT a missing-image problem — all images exist in MongoDB.
>
> **Actual cause:** Duplicate dates in rider history. Example: Marco Marcato 2020 has `alula-tour/2020/stage-1` appearing 3 times on `2020-02-04`. The rolling performance calculation at `sequences_image_encoder.py:113-123` does `pivot_table('points', 'date', ...).merge(X_encoder, on='date')`. The pivot deduplicates by date, but the merge back produces fewer rows when dates collide. The image list (`X_encoder_img_df`) and numerical list (`X_encoder_num`) then have different lengths.
>
> **The image filter in `preprocess_v2.py:474-478` works correctly** — it filters races without images. But it filters on the TOUR stages (decoder), not on every race in the rider's pre-tour season (encoder). This is fine because images exist — the mismatch is from the merge logic.
>
> **Impact:** 84% of riders still work (2,095/2,491). The 16% skipped are riders with duplicate-date races in their pre-tour history — common for riders who raced in overlapping events on the same day (e.g. national champs + stage race on same date in the DB).

| Sub | Task | Files | Est. | Status |
|-----|------|-------|------|--------|
| S22-1 | **Deduplicate by race_ref before pivot** — drop duplicate race_refs in season_data before the rolling window calculation. Keep first occurrence | `sequences_image_encoder.py` | 30 min | ⬜ |
| S22-2 | **Align encoder num and img after filtering** — after `.tail(maxlen_num)` on both, verify they use the same race_refs. If not, intersect and keep only shared races | `sequences_image_encoder.py` | 30 min | ⬜ |
| S22-3 | **Test** — verify rider that previously failed (e.g. marco-marcato 2020 TDF) now produces valid sequences | `tests/` | 30 min | ⬜ |

---

### S20 — Image ablation study · ~2h

> **Key questions:**
> 1. Do images actually help? (100-dim → Dense → 16-dim is heavy compression)
> 2. Are the autoencoders good? (check reconstruction quality)
> 3. Frozen vs trainable encoders?
> 4. HSV green masking still works on 2025 PCS images?

| Sub | Task | Est. | Status |
|-----|------|------|--------|
| S20-1 | **Check autoencoder reconstruction** — load encoder+decoder, reconstruct samples, visual inspect | 30 min | ⬜ |
| S20-2 | **Ablation: images vs no-images** — compare AUC | 1 h | ⬜ |
| S20-3 | **Ablation: frozen vs trainable** | 30 min | ⬜ |

---

## 6. Potential Sprints (evaluate after S8 results)

### S21 — Structured GPS/altitude profiles as features · ~4h (research + implementation)

> **Why:** Current terrain information comes from: `profile_score` (1 number), `vert_meters` (1 number), `parcours_type` (1 category), and profile images (128×128 → autoencoder → 100-dim → Dense → 16-dim). The image pipeline is complex (7 steps, 4 MongoDB collections) and we don't know if the autoencoder preserves what matters.
>
> **What actually predicts winners:**
> - Final km gradient — uphill finish = climbers, flat = sprinters
> - Total climbing in last 30km — breakaway survival
> - Number of categorized climbs — race hardness
> - Max altitude — high altitude (>2000m) favors specific riders
>
> **Structured approach:** Scrape per-km gradient data from ClimbByBike.com or similar. Store as numeric array `[2%, 4%, 8%, 12%, ...]` per stage. Extract engineered features: `final_km_gradient`, `last_30km_vert`, `max_altitude`, `num_climbs`, `avg_gradient_top3_climbs`. These are direct, interpretable features — no autoencoder needed.
>
> **Decision gate:** Run S20 (image ablation) first. If images help → GPS data is supplementary. If images DON'T help → GPS features could replace the entire image pipeline and simplify the model significantly.

| Sub | Task | Est. | Status |
|-----|------|------|--------|
| S21-1 | **Evaluate data sources** — check ClimbByBike, LaCourse, Strava segments for per-km gradient data availability. How many of our races are covered? | 1 h | ⬜ |
| S21-2 | **Scrape + store** — build scraper for gradient data, store as array per race_ref in MongoDB | 1.5 h | ⬜ |
| S21-3 | **Engineer features** — extract `final_km_gradient`, `last_30km_vert`, `max_altitude`, `num_climbs` from raw gradient array | 1 h | ⬜ |
| S21-4 | **Compare** — train with GPS features vs images vs both. Does structured data outperform autoencoder? | 1 h | ⬜ |

---

## 7. Long-term

- **Hyperparameter search framework** — replace `random.choice` loops with a proper search framework (e.g. Ray Tune)
- **Classics model** — separate model for one-day races (different sequence structure, no decoder stages)
- **Ensemble** — combine predictions from multiple training runs for more stable output
- **Feature importance analysis** — permutation importance to identify which features actually contribute
- **Replace MongoDB image storage with local file cache** — pre-extract to HDF5 for faster training

---

## Sprint order

```
 DONE                                    NEXT UP
 ────                                    ───────
 S1  ✅ cleanup breakpoints              S7  re-enable GPU ← quick win
 S2  ✅ masking fix (MASK_VALUE=-9999)   S8  retrain baseline ← THE BIG TEST (target: beat AUC 0.742)
 S3  ✅ config + seeds                   S9  evaluate two-stage
 S4  ✅ feature validation                ↓
 S5  ✅ preprocessing bugs               S20 image ablation (if needed)
 S6  ✅ rolling window audit              ↓
 S12 ✅ scraper test suite               S14-3/4/5 archive old scrapers
 S13 ✅ validation layer                 S15 scraper health check
 S14 ✅ pcs_selectors + scraper          S16 archive unused models
 S18 ✅ images scraped + encoded         S17 consolidate duplicates
 S19 ✅ sequencing fixes
 S8b ✅ per-feature normalization fix
     ✅ Vuelta 2025 (21/21 stages)
     ✅ DB: 663k records → Oct 2025
```

> **Next: S8 (retrain).** All blockers cleared. Run `python train_baseline.py` — trains single-stage then two-stage, logs to MLflow `baseline_after_fixes`. Target: beat AUC 0.742.
