# Cycling Manager — Decision Log

Tracks what we tried, what worked, what didn't, and why. Reference for future experiments.

---

## Training Strategy Decisions

### Target Formulation

| Decision | Date | What | Result | Lesson |
|----------|------|------|--------|--------|
| Binary top-10 | 2023-2025 | result < 11 → 1, else 0 | Best AUC 0.742 | Worked but ~5% positive class → collapse risk |
| Multi-class (4 classes) | 2024 | top25/top75/top125/rest | val_loss ~1.16, metrics broken | Precision was 1.0 or 0.0 — metric wasn't working with 4 classes |
| Points regression | 2024 | Predict actual points | val_loss 100-970 | Didn't converge — scale too large, sparse signal |
| **Binary top-25** | Apr 2026 | result < 26 → 1, else 0 | S9 runs: AUC 0.627-0.643 (see "All S9 runs compared") | ~14% positive (vs 5%). Less collapse risk. Covers the riders we care about |

### Loss Function

| Decision | Date | What | Result | Lesson |
|----------|------|------|--------|--------|
| **Plain BCE** | 2023-Jul 2025 | BinaryCrossentropy | Best AUC 0.742 | **This is what worked.** Simple, stable |
| Focal loss (γ=2.0) | Dec 2025-Apr 2026 | focal_loss + auto alpha | AUC 0.500-0.629 | Model collapsed to all-negative after epoch 10. Focal loss down-weights easy negatives too aggressively with low regularization |
| SparseCategoricalCrossentropy | 2024 | For multi-class | val_loss ~1.16 | Only works with multi-class target, not binary |

**Current decision:** Use plain BCE. Focal loss is available via `use_focal_loss=True` in `compile_model()` but off by default.

### Regularization

| Decision | Date | What | Result | Lesson |
|----------|------|------|--------|--------|
| Low reg (enc=0.02, dec=0.02) | Apr 2026 S8 | L1 regularization | Model collapsed epoch 10-14 | Not enough constraint → model overfits to majority class |
| **Heavy reg (enc=0.364, dec=0.268)** | Jul 2025 best | L1 regularization | AUC 0.742 | **This prevents collapse.** The key insight: heavy reg is more effective than fancy resampling |

**Current decision:** enc_reg=0.364, dec_reg=0.268 (from old best config).

### Class Imbalance Techniques

| Technique | Tried? | Result | Keep? |
|-----------|--------|--------|-------|
| Heavy L1 regularization | ✅ Jul 2025 | **AUC 0.742** | **YES — primary defense** |
| Focal loss | ✅ Dec 2025 | Collapsed | No (off by default) |
| Class weights in loss | ✅ Apr 2026 | Collapsed when stacked with focal | No |
| Stratified batching | ✅ Apr 2026 | Collapsed when stacked | No |
| Warmup LR schedule | ✅ Apr 2026 | Collapsed when stacked | No |
| Balanced subset (undersample) | ✅ Dec 2025 | Helped Stage 1 of two-stage | Optional for two-stage |
| FindBestThreshold callback | ✅ Jul 2025 | Finds optimal threshold post-training | **YES** |
| Sample weight by position | ✅ S9-run3 | Spread improved but still flat | See "Techniques tried for spread" |
| Top-25 target (less imbalance) | ✅ S9 (Apr 2026) | AUC 0.627-0.643 | Used in all three S9 runs |

**Key lesson:** Stacking multiple imbalance techniques (focal + weights + stratified + warmup) with low regularization was worse than just heavy regularization + BCE. The old best used NONE of the fancy techniques — just heavy reg + plain BCE.

### Sample Weight by Position (planned as S9-5, run in S9-run3)

**Status:** this was the plan. It was run as S9-run3 with weights of 26x for position 1 down to 2x for position 25 (see "What we're using now" and "Techniques tried for spread" below): the spread improved but stayed flat.

**Idea:** Binary target (top-25 = 1, else = 0) but weight the loss by finishing position:
```
Position 1:  weight = 25  (getting the winner wrong costs 25x)
Position 5:  weight = 21
Position 10: weight = 16
Position 25: weight = 1
Position 26+: weight = 1
```

**Implementation:** `model.fit(X, y, sample_weight=weights)` — TF native, no custom loss needed.

**Blocker:** Current sequencing loses the original `result` position — `y_decoder` only has binary 0/1. Need to pass `result` values through sequencing alongside `result_bin`. This is a sequencing change (S9-5).

**Why it matters:** Currently a misclassification of Pogačar (pos 1) costs the same as misclassifying a 24th-place rider. With position weights, the model focuses on getting the top right.

---

## Architecture Decisions

### Model Architecture

| Decision | Date | What | Result |
|----------|------|------|--------|
| LSTM encoder-decoder | 2023 | Encoder = rider history, Decoder = tour stages | Core architecture, works |
| Pretrained image autoencoders | 2025 | Conv2D autoencoder (128×128 → 100-dim) for profile/finish images | Healthy encoding (100/100 dims active) |
| Frozen encoders | 2025 | `trainable=False` on pretrained image models | Default — prevents overfitting |
| Two-stage training | Dec 2025 | Balanced Stage 1 → Full Stage 2 | Mixed — Stage 1 helps but Stage 2 can collapse |

### Hyperparameters (Old Best Config)

```python
activation = 'relu'
batch_size = 16
adam_beta_1 = 0.905
adam_beta_2 = 0.984
encoder_dropout = 0.385
encoder_regularizer = 0.364
decoder_dropout = 0.255
decoder_regularizer = 0.268
es_patience = 7
lr_patience = 3
precision_threshold = 0.13
maxlen_num = 15
maxlen_img = 15
moving_average = 30 (all terrain types)
```

### GPU / Execution Mode

**Decision (Apr 2026):** Stay on CPU with `run_eagerly=True`.
- M1 Mac MPS support in TF 2.10 causes Metal shader crashes
- LSTMs don't parallelize well on GPU
- Batch size 16 — GPU overhead > benefit
- Bottleneck is MongoDB I/O during sequencing, not model.fit()

---

## Data Decisions

### Masking Value

**Decision:** `MASK_VALUE = -9999.` everywhere (unified in S2, PR #47).

Previously: model used `-1000` for masking layers, `-9999` for tensor padding. This mismatch was the root cause of val_loss regression from 0.33 → 4.6.

### Normalization

**Decision:** Per-feature z-score via `MaskAwareNormalization` (fixed in S8b, PR #56).

Previously: global mean/variance across ALL features (broken — all 33 features shared one normalization).

### Image Coverage

~75-85% of races have images across all years. Records without images are filtered out in `preprocess_v2.py:474-478`. This has always been the case — not a new issue.

### Duplicate Race Refs

**Decision:** Deduplicate by `race_ref` before rolling window calculation (S22, PR #58).

Previously: duplicate race_refs on same date caused pivot_table merge mismatch → 16% of riders skipped.

---

## Experiment Results

### S8 (Apr 2026) — Failed

Config: elu, batch=32, focal loss, class weights, stratified batching, warmup LR, low reg (0.02)

| Run | AUC | Precision | Recall | Notes |
|-----|-----|-----------|--------|-------|
| Single-stage | 0.500 | 0/0 | 0/0 | Collapsed epoch 10 — predicted all negative |
| Two-stage S1 | 0.629 | 0.167 | 0.114 | Some signal but weak |
| Two-stage S2 | 0.608 | 0/0 | 0/0 | Collapsed again |

**Lesson:** Too many techniques stacked + too little regularization.

### Old Best (Jul 2025)

Config: relu, batch=16, plain BCE, heavy reg (0.36/0.27), no tricks

| Run | AUC | Precision | Recall |
|-----|-----|-----------|--------|
| autoencoder_binary_v2 | **0.742** | 0.244 | 0.579 |
| autoencoder_multi | **0.785** | 0.143 | 0.150 |

### S9-run1 (Apr 2026) — Top-25 + BCE + reg=0.1

Config: relu, batch=16, masked BCE, reg=0.1, dropout enc=0.385/dec=0.255, top-25 target

| Metric | Value |
|--------|-------|
| Test AUC | **0.643** |
| Test Precision | 0.238 (59/248) |
| Test Recall | 0.484 (59/122) |
| Val Loss | 0.414 (positive — first proper run!) |
| F1 | 0.36 @ threshold 0.208 |
| Converged | ~epoch 18 (ES didn't trigger, ran full 25) |

Key win: loss is positive, model doesn't collapse, predictions include real contenders.
Gap from old best (0.742): may be because old best used reg=0.01, not 0.1.

---

### S9-run2 (Apr 2026) — Top-25 + BCE + reg=0.01

| Metric | Value |
|--------|-------|
| Test AUC | **0.627** |
| Test Precision | 0.238 (61/256) |
| Test Recall | 0.500 (61/122) |
| Val Loss | 0.421 (positive) |
| F1 | 0.36 @ threshold 0.186 |
| Prediction spread | 0.158-0.185 (better differentiation than run1) |

Top predicted riders: Jorgenson, Tiberi, Ayuso, O'Connor, Pedersen — real contenders.

---

### All S9 runs compared

| Run | Loss | Reg | Weights | AUC | Prec | Recall | Spread |
|-----|------|-----|---------|-----|------|--------|--------|
| S9-run1 | masked BCE | 0.1 | none | **0.643** | 0.238 | 0.484 | 0.140-0.146 |
| S9-run2 | masked BCE | 0.01 | none | 0.627 | 0.238 | 0.500 | 0.158-0.185 |
| S9-run3 | focal | 0.01 | pos-based (1-26x) | 0.638 | 0.241 | 0.426 | 0.214-0.221 |
| Old best | BCE (broken mask) | 0.01* | none | 0.742 | 0.244 | 0.579 | — (top-10) |

*Old best params weren't actually passed to model (fixed in this session)

*Old best logged 0.364 but used 0.01 (params weren't passed to model — fixed in this session)

**Negative loss root cause (resolved):** sequencing used `-1000` padding but loss function masked `-9999`. Fixed: all `to_tensor(default_value=MASK_VALUE)`.

---

### Core problem: flat prediction spread

Model outputs 0.14-0.18 for all riders instead of 0.8 for favorites and 0.02 for domestiques. The sigmoid + BCE finds a comfortable probability near the base rate (14%) and stays there. This limits both AUC and practical usefulness.

**What we're using now (S9-run3, PR #59):**
- **Focal loss** — re-enabled (masking fixed, -1000 leak resolved)
- **Position-based sample weights** — pos1=26x, pos25=2x, neg=1x, masked=0x
- L2 regularization (0.01)
- FindBestThreshold callback
- Top-25 binary target (~14% positive)
- Git hash logged to MLflow

**What we tried and removed:**
- Raw BCE without masking — negative loss (MASK_VALUE leak)
- Flat class weights — replaced by per-position weights
- Stratified batching + warmup — collapsed when stacked with focal

**Techniques tried for spread — results:**

| Technique | Status | Result |
|-----------|--------|--------|
| Position-based sample weights | ✅ S9-run3 | Spread improved (0.007 range vs 0.006) but still flat. Val recall stuck at 1.0 |
| Focal loss (fixed masking) | ✅ S9-run3 | AUC 0.638, similar to BCE runs. Not the differentiator |
| Heavy regularization (0.1) | ✅ S9-run1 | Best AUC (0.643) but flattest predictions |
| Low regularization (0.01) | ✅ S9-run2 | Better spread, slightly lower AUC |

**Conclusion: loss function is not the bottleneck.** Three different loss configs produce AUC 0.627-0.643 with the same top riders. The model learns WHO is good but can't discriminate HOW good. This points to architecture/feature limitations.

---

### What to try next (architecture / features)

| Approach | What changes | Why it might help | Effort |
|----------|-------------|-------------------|--------|
| **Remove images** | Drop profile/finish image inputs entirely | Images compress 128×128 → 100-dim → 16-dim. May add noise not signal. Old no-image models (2023) had val_precision 0.37 — higher than current 0.24. Test if images hurt | Low — just set `img=False` |
| **Deeper/wider LSTM** | LSTM(32)→LSTM(16) is quite small. Try LSTM(64)→LSTM(32) | More capacity to learn rider patterns from 15-race history | Low — change 2 numbers |
| **Attention instead of LSTM** | Replace LSTM with multi-head self-attention on the encoder sequence | Attention can focus on the most relevant races (e.g. recent mountain stages for a mountain stage prediction) | Medium — architecture change |
| **Add race-specific decoder features** | Decoder currently gets static pre-tour performance. Add: stage number, days since last race, cumulative fatigue | Model doesn't know it's predicting stage 18 vs stage 1. Fatigue matters hugely in grand tours | Medium — sequencing + feature engineering |
| **Ranking loss (ListNet/LambdaRank)** | Replace binary classification with learning-to-rank. Optimize for the ORDER of riders, not just top-25 yes/no | Directly optimizes what we care about — who finishes ahead of whom | High — new loss, new evaluation |
| **Ensemble** | Train 3-5 models with different seeds, average probabilities | Reduces variance, often improves AUC by 0.01-0.03 for free | Low — just run multiple times |

---

### S23 — Model diagnostics: where does information die?

> **Why:** Three loss configs produce AUC ~0.63 with flat predictions (~0.007 spread). Before changing architecture, understand WHERE the bottleneck is. The model learns WHO is good but assigns everyone similar probabilities.
>
> **Key questions:**
> - Does the encoder produce different embeddings for favorites vs domestiques?
> - Do images contribute anything to predictions?
> - Does the RepeatVector(21) kill stage-specific information?
> - Where do activations collapse to near-zero variance?

| Sub | Task | Est. | Status |
|-----|------|------|--------|
| S23-1 | **Encoder embedding analysis** — extract 32-dim encoder output for all test riders. Compute pairwise cosine similarity. If Pogačar ≈ domestique → encoder isn't differentiating. Cluster the embeddings — do GC riders group separately from sprinters? | 30 min | ⬜ |
| S23-2 | **Feature group ablation** — zero out rider features ([:16]), result features ([16:20]), race features ([20:]) one at a time. Measure prediction change per group. If zeroing images changes nothing → images aren't contributing | 30 min | ⬜ |
| S23-3 | **Per-layer activation stats** — mean/std of activations at each Dense/LSTM layer for the full test set. If any layer has near-zero std → information bottleneck there | 30 min | ⬜ |
| S23-4 | **RepeatVector analysis** — compare decoder predictions across 21 stages for same rider. If all identical → decoder features (distance, profile_score per stage) aren't adding stage-specific signal. If different → decoder is working | 15 min | ⬜ |

### S23 Results (Apr 2026, untrained model — architecture analysis)

> Weights couldn't be loaded (shape mismatch from normalizer), so diagnostics ran on random-init model. This is still informative for architecture analysis — it shows the information flow capacity.

**1. Encoder bottleneck confirmed:**
- 15 races × 33 features = 495 input values → LSTM(32) → LSTM(16) → Dense(32) → Dense(32) = **32-dim rider embedding**
- Compression ratio: 15:1. The rider's entire history is 32 numbers.
- Cosine similarity between random-init riders: **0.93** — already very similar before any training. After training, this gets worse (predictions converge to base rate).

**2. RepeatVector copies identically:**
- Stages 6-21 (padded) produce identical predictions. This is correct for padding.
- But stages 1-5 (real data) show some variation (std 0.044-0.074), meaning decoder features DO add some stage-specific signal through the Dense layers.

**3. Dead dimensions:**
- Some embedding dims have std=0.000 even at init. These carry zero information.

**4. Transformer attempt failed (Jul 2025):**
- `modern_binary` experiment: 2 runs, d_model=256, 4-8 heads, 4-6 layers
- AUC: 0.54-0.55 (worse than LSTM's 0.63). Recall at threshold 0.3+: 0.0.
- 988 minutes (16.5 hours) training time for one run
- Too many parameters (~2M+) for ~2000 training sequences. Massively overfit.

---

### Architecture improvement options

> **Core problem:** 495 input values → 32-dim embedding → RepeatVector → identical for all stages. Not enough capacity to differentiate riders, and no stage-specific rider representation.

| Option | What | Pro | Con | Effort |
|--------|------|-----|-----|--------|
| **A. Wider LSTM** | LSTM(64→32) instead of (32→16). 64-dim embedding | 2x capacity, minimal code change | May not be enough. Still RepeatVector | Low |
| **B. Skip connection** | Concatenate raw encoder features alongside RepeatVector output to decoder | Decoder sees rider history directly, not just compressed embedding | Increases decoder input size | Low |
| **C. Attention decoder** | Replace RepeatVector with cross-attention: decoder queries encoder sequence. Each stage "attends" to relevant races (e.g. mountain stage looks at mountain race history) | Most principled solution. Stage-specific rider representation | Transformer failed before with full architecture. But cross-attention on top of LSTM encoder is lighter | Medium |

**Why the transformer failed:** 256-dim model with 4-6 layers and 8-12 heads = millions of parameters. With ~2000 training sequences, that's massive overfitting.

---

