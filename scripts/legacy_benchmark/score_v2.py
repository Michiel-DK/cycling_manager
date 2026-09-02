"""P1: train the v2 image-encoder on the clean holdout, score on Giro 2026.

v2's active code is already bug-free (MASK_VALUE=-9999 consistent, preprocessing handled), so
this IS the corrected variant. Trains the CyclingModel exactly as train_image_encoder.train()
builds it (encoded image mode), predicts Giro 2026, and scores through the shared benchmark scorer.

The eval unit is one row per (rider, stage) of Giro 2026 with the actual finishing position, built
from the neural test split itself (so coverage = the riders the image pipeline could sequence).

Run (after build_neural_seq.py in encoded mode):
  python scripts/legacy_benchmark/score_v2.py
"""
import os, sys, json, pickle
import numpy as np

os.environ.setdefault('SPLIT_MODE', 'v11')
os.environ.setdefault('SPLIT_TRAIN_END', '2024')
os.environ.setdefault('SPLIT_VAL_YEAR', '2025')
os.environ.setdefault('SPLIT_TEST_YEAR', '2026')
os.environ.setdefault('SPLIT_TEST_RACE', 'giro-d-italia')
os.environ.setdefault('MONGO_PROFILES', 'encoded_profiles_100')
os.environ.setdefault('MONGO_FINISH', 'encoded_finish_100')
os.environ.setdefault('ENCODER_PROFILE', 'profiles/encoder_model_cpu.h5')
os.environ.setdefault('ENCODER_FINISH', 'finish/encoder_model_cpu.h5')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scorer import score_rider_stage, format_report

SEQ = os.path.join(HERE, 'seq_cache')
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)


def load_split(name):
    with open(os.path.join(SEQ, f'{name}.pkl'), 'rb') as f:
        d = pickle.load(f)
    t = d['tensors']
    # get_seq (y_encoder=False) order: X_dec_num, y_dec, X_enc_num, X_prof_dec, X_fin_dec,
    #                                  X_prof_enc, X_fin_enc, y_img_enc, result_positions
    return {
        'dec_num': np.asarray(t[0], np.float32), 'y': np.asarray(t[1], np.float32),
        'enc_num': np.asarray(t[2], np.float32),
        'prof_dec': np.asarray(t[3], np.float32), 'fin_dec': np.asarray(t[4], np.float32),
        'prof_enc': np.asarray(t[5], np.float32), 'fin_enc': np.asarray(t[6], np.float32),
        'pos': np.asarray(t[8], np.float32), 'riders': d['successful_riders'],
    }


def model_inputs(s):  # order matches train_image_encoder X_train_list
    return [s['enc_num'], s['prof_enc'], s['fin_enc'], s['dec_num'], s['prof_dec'], s['fin_dec']]


def main():
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    from cycling_manager.models.image_encoder_base import CyclingModel
    from cycling_manager.main.train_image_encoder import get_bias, set_global_seed
    set_global_seed(42)  # reproducible

    tr, va, te = load_split('train'), load_split('val'), load_split('test')
    print(f"train {tr['enc_num'].shape} imgs {tr['prof_enc'].shape} | "
          f"val {va['enc_num'].shape} | test {te['enc_num'].shape}")

    cm = CyclingModel(
        X_decoder_num_ls=tr['dec_num'], y_decoder_ls=tr['y'], X_encoder_num_ls=tr['enc_num'],
        X_profile_decoder_ls=tr['prof_dec'], X_finish_decoder_ls=tr['fin_dec'],
        X_profile_encoder_ls=tr['prof_enc'], X_finish_encoder_ls=tr['fin_enc'],
        y_img_encoder_ls=None, initial_bias=get_bias(tf.convert_to_tensor(tr['y'])),
        encoder_dropout=0.3, encoder_regularizer=0.02, decoder_dropout=0.3,
        decoder_regularizer=0.02, activation='elu', lstm_units=(32, 16))
    # The model normally EMBEDS the autoencoder (TimeDistributed(encoder)) expecting raw 128x128.
    # We already encoded the images offline with that SAME autoencoder (encoded_*_100), so we swap
    # the embedded encoder for an identity pass-through: mathematically the same network, but it now
    # consumes the small 100-dim latents (fits RAM). Equivalent to a frozen pretrained encoder.
    class _Identity(tf.keras.layers.Layer):
        def call(self, x):
            return x
        def compute_output_shape(self, input_shape):
            return input_shape
    cm.encoder_profiles_model = _Identity(name='latent_passthrough_prof')
    cm.encoder_finish_model = _Identity(name='latent_passthrough_fin')
    cm.model = cm.build_model()
    cm.compile_model(0.09, 0.9, 0.99, use_focal_loss=True)

    from tensorflow.keras.callbacks import EarlyStopping
    print("\n=== training v2 image-encoder (clean holdout) ===")
    cm.model.fit(
        model_inputs(tr), tr['y'],
        validation_data=(model_inputs(va), va['y']),
        epochs=30, batch_size=16, verbose=2,
        callbacks=[EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)],
    )

    # --- predict Giro 2026 ---
    pred = np.asarray(cm.model.predict(model_inputs(te), verbose=0)).squeeze()  # (184, 21)
    riders = [r[0] if isinstance(r, (list, tuple)) else r for r in te['riders']]
    # neural score lookup by (rider, stage_idx)
    nn = {}
    for ri, rider in enumerate(riders):
        for st in range(pred.shape[1]):
            nn[(rider, st)] = float(pred[ri, st])

    # --- eval unit: one row per (rider, stage), positions from the test split's result tensor ---
    # te['pos'] is get_seq's result_positions: actual finishing position per decoder stage
    # (0 / NaN = padded or no result -> relevance 0 in the scorer).
    pos_arr = np.asarray(te['pos'], dtype=float)
    scores, meta, positions, miss = [], [], [], 0
    for ri, rider in enumerate(riders):
        for st in range(pred.shape[1]):
            p = pos_arr[ri, st] if (pos_arr.ndim == 2 and st < pos_arr.shape[1]) else float('nan')
            if not np.isfinite(p):
                p, miss = 0.0, miss + 1
            scores.append(nn[(rider, st)]); meta.append((rider, 2026, 'giro-d-italia', st)); positions.append(p)
    print(f"\nscoring {len(scores)} rider-stage rows for {len(riders)} riders ({miss} without a result)")

    res = score_rider_stage(scores, meta, positions, model_name='v2 image-encoder (corrected)')
    print("\n" + format_report(res))

    # --- dump full predictions ---
    import csv
    # per rider-stage
    with open(os.path.join(OUT, 'v2_pred_perstage.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rider', 'stage', 'score', 'actual_pos'])
        for (rider, yr, tour, stage), sc, pos in zip(meta, scores, positions):
            w.writerow([rider, int(stage), f'{sc:.5f}', int(pos)])
    # per-rider GC-consistency ranking (sum of per-stage scores)
    tot = {}
    for (rider, *_), sc in zip(meta, scores):
        tot[rider] = tot.get(rider, 0.0) + sc
    ranked = sorted(tot.items(), key=lambda kv: kv[1], reverse=True)
    with open(os.path.join(OUT, 'v2_pred_gc.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rank', 'rider', 'gc_score'])
        for i, (rider, s) in enumerate(ranked, 1):
            w.writerow([i, rider, f'{s:.4f}'])
    print("\nv2 predicted GC ranking (top 20):")
    for i, (rider, s) in enumerate(ranked[:20], 1):
        print(f"  {i:2d}. {rider:<28} {s:.3f}")
    print(f"\nsaved v2_pred_perstage.csv + v2_pred_gc.csv")

    out = dict(res)
    fav = dict(out['favorite_separation']); fav['predicted_top5'] = [[str(a), float(b)] for a, b in fav['predicted_top5']]
    out['favorite_separation'] = fav
    out['_meta'] = {'split': 'train<=2024 / val=2025 GT / test=Giro2026', 'image_mode': 'encoded_100',
                    'aligned_rows': len(scores), 'missing_rows': miss}
    with open(os.path.join(OUT, 'v2_score.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}/v2_score.json")


if __name__ == '__main__':
    main()
