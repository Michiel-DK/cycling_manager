# Cycling Manager - Quick Reference Guide

## 🚀 Training Scripts (cycling_manager/main/)

### Image-Based Models
- **`train_image_encoder.py`** - Train base image encoder (LSTM + pretrained autoencoders)
- **`train_modern.py`** - Train modern transformer model 🌟 **RECOMMENDED FOR NEW WORK**

### Combo Models (Numerical + Images)
- **`train_combo_binary.py`** - Binary classification
- **`train_combo_multi.py`** - Multi-class classification
- **`train_combo_multi_v2.py`** - Multi-class with v2 sequences
- **`train_combo_multi_old.py`** - Alternative approach

### Specialized Models
- **`train_classics.py`** - Classic one-day races
- **`train_full_season_v4.py`** - Full season predictions (ConvLSTM)
- **`train_full_season_v5.py`** - Full season predictions (Conv2D)

---

## 🧠 Model Architectures (cycling_manager/models/)

### Image Encoders
- **`image_encoder_base.py`** - Base LSTM encoder-decoder
- **`image_encoder_enhanced.py`** ⭐ **BEST** - Enhanced with residuals & adaptive regularization

### Combo Models
- **`model_combo.py`** - Flexible (CNN/Dense, binary/multi-class)

### Specialized
- **`model_classics.py`** - Classic races architecture
- **`model_full_season_v2/v4/v5.py`** - Full season variants

### Modern Architecture
- **`modern_cycling_model.py`** 🚀 **FUTURE** - Transformer with diversity loss

### Utilities
- **`model_utils.py`** - Shared attention/layer utilities
- **`model_img_utils.py`** - Custom metrics, focal loss, masking
- **`modern_utils.py`** - Modern model helpers

---

## 📊 Data Pipelines (cycling_manager/sequence/)

- **`sequences_image_encoder.py`** - Image encoder data preparation
- **`sequences_combo.py`** - Combo model sequences
- **`sequences_combo_v2.py`** - Alternative combo sequences
- **`sequences_classics.py`** - Classic races sequences
- **`sequences_full_season.py`** - Full season sequences
- **`sequence_plot.py`** - Visualization utilities

---

## 🎯 Which Model to Use?

### For New Projects
→ **`train_modern.py`** with `modern_cycling_model.py`

### For Production (Best Performance)
→ **`train_image_encoder.py`** with `image_encoder_enhanced.py`

### For Binary Classification
→ **`train_combo_binary.py`** with `model_combo.py`

### For Multi-Class
→ **`train_combo_multi.py`** with `model_combo.py`

### For Classic Races
→ **`train_classics.py`** with `model_classics.py`

### For Full Season Predictions
→ **`train_full_season_v4.py`** or **`train_full_season_v5.py`**

---

## 📝 Key Features by Model

| Model | Images | Attention | Transformer | Diversity | Best For |
|-------|--------|-----------|-------------|-----------|----------|
| `image_encoder_enhanced` | ✅ Pretrained | ❌ | ❌ | ✅ Residuals | Production |
| `modern_cycling_model` | ✅ Pretrained | ✅ | ✅ | ✅ Explicit | Future/Research |
| `model_combo` | ✅ | ❌ | ❌ | ❌ | Flexible |
| `model_full_season_v4` | ✅ | ✅ | ❌ | ❌ | Full season |
| `model_classics` | ✅ | ❌ | ❌ | ❌ | Classics |

---

## 🔄 Migration Path

```
Current (2024-2025):
  image_encoder_base.py
  ↓ UPGRADE TO ↓
  image_encoder_enhanced.py
  ↓ FUTURE MIGRATION ↓
  modern_cycling_model.py
```

---

## 📦 File Naming Convention

- **`train_*.py`** - Training/main scripts
- **`model_*.py`** - Model architecture definitions
- **`sequences_*.py`** - Data pipeline/preprocessing
- **`*_utils.py`** - Utility functions
- **`*_enhanced.py`** - Improved versions with better performance
