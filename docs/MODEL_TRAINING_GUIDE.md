# Cycling Manager - Model Training Guide

## 🎯 Quick Start

### Recommended Training Order
1. **`train_image_encoder.py`** - Baseline (LSTM + pretrained autoencoders)
2. **`train_modern.py`** - Advanced transformer architecture
3. **`train_combo_multi.py`** - Simple multi-class (20 features)
4. **`train_combo_multi_v2.py`** - Advanced multi-class (28+ features with rolling windows)

---

## 📁 Model Architectures

### Image Encoder Models
Located in: `cycling_manager/models/`

#### `image_encoder_base.py`
- **Type**: LSTM encoder-decoder
- **Features**: Pretrained finish & profile encoders
- **Default threshold**: 0.5
- **Use**: Production baseline

#### `image_encoder_enhanced.py` ⭐ **RECOMMENDED**
- **Type**: Enhanced LSTM with residual connections
- **Features**: 
  - Adaptive L2 regularization
  - Multiple residual blocks
  - Lower threshold (0.15)
- **Use**: Best performance for image-based predictions

### Combo Models

#### `model_combo.py`
- **Type**: Flexible encoder-decoder (LSTM + images)
- **Supported Types**: See Model Types section below
- **Use**: Multi-class or binary classification

### Modern Architecture

#### `modern_cycling_model.py` 🚀
- **Type**: Transformer-based
- **Features**:
  - Multi-head attention
  - Cross-attention encoder/decoder
  - Diversity loss
  - Race-specific prediction layers (21)
- **Use**: Most advanced, future direction

### Specialized Models

#### `model_classics.py`
- Classic one-day races
- Conv1D + LSTM

#### `model_full_season_v2/v4/v5.py`
- Full season predictions
- v4: ConvLSTM1D (production)
- v5: Conv2D alternative

---

## 🔧 Model Types for `model_combo.py`

Set via `model_type` parameter or `MODEL_TYPE` environment variable.

### Binary Classification

| Type | Image Processing | Architecture | Output |
|------|-----------------|--------------|--------|
| `'cnn_binary'` | Conv1D (100, 10 kernels) | Conv1D → Flatten → Dense | Sigmoid (1 unit) |
| `'dense_binary'` | Flatten → Dense | Flatten → Masking → Dense(1000→1000→100→100→30) | Sigmoid (1 unit) |

### Multi-Class Classification

| Type | Image Processing | Architecture | Output |
|------|-----------------|--------------|--------|
| **`'dense_multi'`** ⭐ | Flatten → Dense | Flatten → Masking → Dense(1000→1000→100→100→30) | Softmax (4 classes) |
| `'1d_cnn_multi'` | Conv2D + Conv1D hybrid | Conv2D → MaxPool → Conv1D → Dense(60→20) | Softmax (4 classes) |
| `'new_model_ot_good_profiles'` | Same as 1d_cnn_multi | Legacy name | Softmax (4 classes) |

**Default**: `'dense_multi'` (used in all training scripts)

---

## 📊 Data Pipelines

Located in: `cycling_manager/sequence/`

### `sequences_image_encoder.py`
- For: `train_image_encoder.py`, `train_modern.py`
- Image + numerical features
- Pretrained autoencoder preprocessing

### `sequences_combo.py`
- For: `train_combo_multi.py`, `train_combo_binary.py`
- **Encoder**: 20 features
- **Decoder**: 6 features
- Simple point accumulation
- Uses: `preprocess.py`

### `sequences_combo_v2.py` ⭐ **ADVANCED**
- For: `train_combo_multi_v2.py`
- **Encoder**: 28+ features with rolling windows
- **Decoder**: 22 features (includes pre-tour performance)
- Uses: `preprocess_v2.py`

#### Key Differences (combo vs combo_v2):

**Encoder Features:**
- **combo**: Static rider types (`hil`, `mon`, `fl`, `sprint`, `tt`)
- **combo_v2**: Rolling 500-day windows for:
  - Terrain performance: `fl`, `hi_fl`, `hi_hi`, `mo_fl`, `mo_mo`
  - Finish types: `bunch sprint`, `reduced sprint`, `solo`, `tt`, `other`
  - Race types: `gt_score`, `one_day_race`, `stage_race`

**Decoder Features:**
- **combo**: 6 basic race features
- **combo_v2**: 22 features (race + pre-tour rider performance)

---

## ⚙️ Training Parameters

### Common Parameters (All Models)

```python
# Data parameters
end = 2022              # Last year for training
start = 2018/2021       # First year (combo: 2018, combo_v2: 2021)
maxlen_num = 20/30      # Max sequence length (numerical)
maxlen_img = 20/30      # Max sequence length (images)
img = True              # Include images
binary = 'multi'        # 'binary', 'multi', 'points', 'regression'
y_encoder = False       # Include results in encoder
num_cap = 999           # Filter races by finish position
img_cap = 999           # Filter images by finish position

# Model architecture
model_type = 'dense_multi'           # See Model Types above
activation = 'relu'/'elu'            # Activation function
states = False/True                  # Use LSTM states
encoder_dropout = 0.2/0.3            # Encoder dropout rate
decoder_dropout = 0.2/0.3            # Decoder dropout rate
encoder_regularizer = 0.01/0.02      # L1/L2 regularization
decoder_regularizer = 0.01/0.02      # L1/L2 regularization

# Training
batchsize = 16/32                    # Batch size
lr_patience = 4                      # Learning rate patience
lr_monitor = 'val_loss'              # LR metric to monitor
es_patience = 9                      # Early stopping patience
es_monitor = 'val_loss'              # ES metric to monitor
precision_threshold = 0.09/0.5       # Classification threshold

# Optimizer
adam_beta_1 = 0.9                    # Adam beta 1
adam_beta_2 = 0.99/0.999             # Adam beta 2

# Prediction
pred_mask = 3                        # Mask for predictions
pred_topn = 40                       # Top N riders to consider
```

### Moving Average Windows

**`train_combo_multi.py`:**
```python
moving_average_dict = {
    1.0: 40,  # Flat terrain
    2.0: 40,  # Hilly-flat
    3.0: 30,  # Hilly-hilly
    4.0: 20,  # Mountain-flat
    5.0: 10   # Mountain-mountain
}
```

**`train_combo_multi_v2.py`:**
```python
moving_average_dict = {
    1.0: 20, 2.0: 20, 3.0: 20, 4.0: 20, 5.0: 20
}
```

### Image Encoder Specific

```python
# Only for train_image_encoder.py
initial_bias = None/Constant(bias)   # Initial output bias
pretrained_model_path = None         # Path to pretrained model
```

### Modern Model Specific

```python
# Only for train_modern.py
d_model = 128                        # Model dimension
num_heads = 8                        # Attention heads
num_layers = 4                       # Transformer layers
dff = 512                            # Feed-forward dimension
use_diversity_loss = True            # Enable diversity loss
diversity_weight = 0.01              # Diversity loss weight
mask_value = -1000.0                 # Masking value
```

---

## 🚀 Running Training

### Basic Usage

```bash
# Activate environment
pyenv shell cycling

# Train image encoder (baseline)
python cycling_manager/main/train_image_encoder.py

# Train modern transformer
python cycling_manager/main/train_modern.py

# Train combo multi-class (simple)
python cycling_manager/main/train_combo_multi.py

# Train combo multi-class (advanced)
python cycling_manager/main/train_combo_multi_v2.py
```

### With Custom Parameters

```bash
# Set environment variables
export MODEL_TYPE='dense_multi'
export ENCODER_FINISH='path/to/finish_encoder'
export ENCODER_PROFILE='path/to/profile_encoder'

# Run training
python cycling_manager/main/train_combo_multi.py
```

### Multiple Runs

Some scripts support multiple runs:
```python
# In train_combo_multi.py
runs = 3  # Train 3 times with different random seeds
```

---

## 📈 Model Outputs

### Binary Classification
- Output: [0, 1]
- Classes: [Not top performer, Top performer]

### Multi-Class Classification (4 classes)
- Output: [class_0, class_1, class_2, class_3]
- Typical classes: [Top 10, Top 20, Top 50, Other]

### Metrics Tracked
- Loss (Binary/Categorical Crossentropy)
- Precision (masked for sequences)
- Recall (masked for sequences)
- Custom metrics (MaskedPrecision, MaskedRecall)

---

## 💾 Model Saving

Models are saved via `registry_2.save_model()` with:
- Model architecture
- Weights
- Training history
- Hyperparameters
- Performance metrics

Location: Check `model_bucket/` directory

---

## 🔍 Feature Engineering Details

### Encoder Features by Pipeline

**sequences_combo.py (20 features):**
```
Rider: weight, height, time_spent, time_to_first, time
Types: hil, mon, fl, sprint, tt
Race: startlist_quality, distance, vert_meters, profile_score, parcours_type_num
Results: points, result_bin, result, result_multi
Meta: race_ref
```

**sequences_combo_v2.py (28+ features):**
```
Terrain Performance (500d rolling): fl, hi_fl, hi_hi, mo_fl, mo_mo
Finish Performance (500d rolling): bunch sprint, reduced sprint, solo, tt, other
Race Type Performance (500d rolling): gt_score, one_day_race, stage_race
Rider: weight, height, birth_year, time_spent, time_to_first, time
Race: startlist_quality, parcours_type_num, Won how:, race_ref
Results: result, result_bin, result_multi
Flags: gt_binary, cl_binary
```

### Decoder Features by Pipeline

**sequences_combo.py (6 features):**
```
Rider: weight, height
Race: startlist_quality, distance, vert_meters, profile_score
```

**sequences_combo_v2.py (22 features):**
```
Rider: weight, height, birth_year
Race: distance, profile_score, startlist_quality, parcours_type_num, vert_meters
Pre-tour Performance (13): fl, hi_fl, hi_hi, mo_fl, mo_mo, 
                          bunch sprint, reduced sprint, solo, tt, other,
                          gt_score, one_day_race, stage_race
```

---

## 🎯 Best Practices

1. **Start with baseline**: Run `train_image_encoder.py` first
2. **Compare architectures**: Run both `train_combo_multi.py` and `train_combo_multi_v2.py`
3. **Test modern**: Run `train_modern.py` to evaluate transformer performance
4. **Monitor metrics**: Track both loss and custom masked metrics
5. **Validate threshold**: Adjust `precision_threshold` based on validation performance
6. **Use checkpoints**: Enable ModelCheckpoint for best model saving
7. **TensorBoard**: Enable for training visualization

---

## 📝 Notes

- All training scripts use **early stopping** (default patience: 9)
- **Learning rate reduction** on plateau (default patience: 4)
- Models use **masking** for variable-length sequences (mask_value: -1000)
- Image encoders require **pretrained autoencoders** (set via environment variables)
- Modern model supports **pretrained image encoders** but has fallback processors

---

## 🐛 Troubleshooting

### GPU/CPU Issues
- Models set `CUDA_VISIBLE_DEVICES="-1"` by default (CPU only)
- `TF_DISABLE_MPS="1"` for Mac Metal compatibility
- Modify in script header if you want GPU

### Memory Issues
- Reduce `batchsize`
- Reduce `maxlen_num` / `maxlen_img`
- Reduce `num_cap` / `img_cap` to filter more data

### Performance Issues
- Check `precision_threshold` - may need tuning
- Verify data quality with `num_cap` / `img_cap` filters
- Monitor for class imbalance (check bias calculation)

### Import Errors
- Ensure `pyenv shell cycling` is active
- Install requirements: `pip install -r requirements.txt`
- Check MongoDB connection for sequence generation

---

## 📚 Related Files

- **Preprocessing**: `cycling_manager/preprocessing/preprocess.py`, `preprocess_v2.py`
- **Utilities**: `cycling_manager/utils.py`, `model_utils.py`, `model_img_utils.py`
- **Metrics**: `cycling_manager/metrics.py`
- **Registry**: `cycling_manager/registry_2.py`
- **Parameters**: `cycling_manager/params.py`
