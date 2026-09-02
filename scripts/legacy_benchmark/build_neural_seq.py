"""Build + cache the neural (image-encoder) sequences for the clean holdout, once.

This is the expensive step (~35 min: per-rider sequences + Mongo image fetch) shared by
BOTH retraining and inference. Splits:
  train <= 2024 / val = 2025 GTs / test = Giro 2026.

Saves each split's raw get_seq tensors to scripts/legacy_benchmark/seq_cache/<split>.pkl so
the train/infer/score steps can load instantly and share one rider-stage meta.

Run (backgroundable):
  python scripts/legacy_benchmark/build_neural_seq.py
"""
import os
import time
import pickle

os.environ.setdefault('SPLIT_MODE', 'v11')
os.environ.setdefault('SPLIT_TRAIN_END', '2024')
os.environ.setdefault('SPLIT_VAL_YEAR', '2025')
os.environ.setdefault('SPLIT_TEST_YEAR', '2026')
os.environ.setdefault('SPLIT_TEST_RACE', 'giro-d-italia')
# ENCODED image mode — 100-dim latents (tiny), how v2 was actually trained.
# (Raw 128x128 mode is ~160x bigger and OOMs on 16GB RAM.) 2026 imgs were encoded
# via scripts/encode_images_to_mongo.py before this build.
os.environ['MONGO_PROFILES'] = 'encoded_profiles_100'
os.environ['MONGO_FINISH'] = 'encoded_finish_100'

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'seq_cache')
os.makedirs(OUT, exist_ok=True)

# get_seq kwargs match the active image-encoder pipeline (v2). img=True for the image tower.
SEQ_KWARGS = dict(maxlen_num=30, maxlen_img=30, img=True, binary='binary',
                  y_encoder=False, num_cap=999, img_cap=999, resnet=False)


def main():
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # CPU-only (avoid Apple-Metal Fill bug)
    from cycling_manager.main.train_image_encoder import preproc, get_seq

    t0 = time.time()
    print("[build_neural_seq] preproc (full load + v11 split)...", flush=True)
    df, train_df, val_df, test_df = preproc(2025, 2020)
    print(f"[build_neural_seq] preproc done in {(time.time()-t0)/60:.1f} min "
          f"(train={len(train_df)} val={len(val_df)} test={len(test_df)})", flush=True)

    for name, split_df in [('test', test_df), ('val', val_df), ('train', train_df)]:
        # test first — it's the smallest and de-risks image availability for Giro 2026 fast
        ts = time.time()
        print(f"\n[build_neural_seq] get_seq({name}) n_rows={len(split_df)} ...", flush=True)
        out = get_seq(df, split_df, **SEQ_KWARGS)
        *tensors, successful_riders = out
        # serialize numpy-friendly: convert tensors to numpy
        import numpy as np
        def _np(x):
            try:
                return np.asarray(x)
            except Exception:
                return x
        payload = {'tensors': [_np(t) for t in tensors],
                   'successful_riders': successful_riders,
                   'seq_kwargs': SEQ_KWARGS}
        with open(os.path.join(OUT, f'{name}.pkl'), 'wb') as f:
            pickle.dump(payload, f, protocol=4)
        print(f"[build_neural_seq] {name}: {len(successful_riders)} riders, "
              f"{len(tensors)} tensors, saved in {(time.time()-ts)/60:.1f} min", flush=True)

    print(f"\n[build_neural_seq] ALL DONE in {(time.time()-t0)/60:.1f} min -> {OUT}", flush=True)


if __name__ == '__main__':
    main()
