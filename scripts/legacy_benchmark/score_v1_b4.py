"""P3: v1 flagship scored on Giro 2026 — using the EXACT Jun-27-2024 code (commit b4df757,
"all added params encoder and decoder"), the version that produced the 28-enc/21-dec features the
checkpoint 20240627-155334 expects.

Feeds current data (has Giro 2026) through b4df757's preprocess + sequences_np (patched: masked
images, json bypass, ipdb neutralized), then the actual 2024 checkpoint -> 4-class softmax ->
P(top-25) per stage -> shared scorer, positions taken from the Giro 2026 results themselves.
"""
import os, sys, json, time
import numpy as np

V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v1_src')
sys.path.insert(0, V1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scorer import score_rider_stage, format_report
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
CKPT = os.path.expanduser(os.environ.get('V1_CHECKPOINT', 'models/full_model/20240627-155334'))


def main():
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import pandas as pd
    import preprocess_b4 as pp
    import sequences_np_b4 as sq

    t0 = time.time()
    print("[v1-b4] preprocess (b4df757 code, current data, sequences=False)...", flush=True)
    df = pp.preprocess(pp.get_data(local=False), sequences=False)
    df['date'] = pd.to_datetime(df['date'])
    giro = df[(df['year'] == 2026) & (df['race_name'].astype(str) == 'giro-d-italia')]
    subset = giro[['name', 'year', 'race_name']].drop_duplicates().rename(columns={'race_name': 'tour'})
    print(f"[v1-b4] Giro 2026: {len(giro)} rows, {subset.shape[0]} riders. Building sequences...", flush=True)

    sq._BENCH_SUCCESS.clear()  # track survived riders for alignment
    out = sq.get_full_sequence(df, subset, maxlen_num=20, maxlen_img=20, img=True,
                               binary='multi', y_encoder=False, num_cap=999, img_cap=999, resnet=False,
                               moving_average_dict={1.0: 20, 2.0: 20, 3.0: 20, 4.0: 20, 5.0: 20})
    arrs = [np.array(o) for o in out]
    print(f"[v1-b4] built in {(time.time()-t0)/60:.1f} min. shapes:", flush=True)
    for i, a in enumerate(arrs):
        print(f"    out[{i}] {a.shape}", flush=True)

    enc = next((a for a in arrs if a.ndim == 3 and a.shape[1:] == (20, 28)), None)
    dec = next((a for a in arrs if a.ndim == 3 and a.shape[1:] == (21, 21)), None)
    if enc is None or dec is None:
        print(f"\n[v1-b4] SHAPE MISMATCH — need enc(N,20,28)+dec(N,21,21). See shapes above.")
        return
    n = enc.shape[0]
    print(f"\n[v1-b4] SHAPES MATCH checkpoint! N={n}", flush=True)

    enc_img = np.zeros((n, 20, 2, 1499), np.float32)
    dec_img = np.zeros((n, 21, 2, 1499), np.float32)
    from cycling_manager.metrics import CustomPrecision
    model = tf.keras.models.load_model(CKPT, compile=False,
                                       custom_objects={'CustomPrecision': CustomPrecision})
    pred = np.asarray(model.predict([enc, dec, enc_img, dec_img], verbose=0))  # (N,21,4)
    p_top = pred[:, :, 1]  # band-1 = P(top-25)
    riders = list(sq._BENCH_SUCCESS)  # survived riders, aligned to prediction rows
    nn = {(riders[ri], st): float(p_top[ri, st]) for ri in range(n) for st in range(p_top.shape[1])}

    # --- eval unit: one row per (rider, stage); actual positions from the Giro 2026 rows ---
    # stage index = chronological order of stage dates, matching the decoder's stage order.
    stage_dates = sorted(giro['date'].unique())
    date_idx = {d: i for i, d in enumerate(stage_dates)}
    pos_lookup = {}
    for _, row in giro.iterrows():
        try:
            pos_lookup[(row['name'], date_idx[row['date']])] = float(row['result'])
        except (TypeError, ValueError, KeyError):
            pass
    scores, meta, positions, miss = [], [], [], 0
    for (rider, st), sc in nn.items():
        p = pos_lookup.get((rider, st), float('nan'))
        if not np.isfinite(p):
            p, miss = 0.0, miss + 1
        scores.append(sc); meta.append((rider, 2026, 'giro-d-italia', st)); positions.append(p)
    print(f"[v1-b4] {len(scores)} rider-stage rows for {n} riders ({miss} without a result)", flush=True)

    res = score_rider_stage(scores, meta, positions, model_name='v1 flagship (2024 checkpoint, masked img)')
    print("\n" + format_report(res))
    # save + dump preds
    tot = {}
    for (rider, *_), sc in zip(meta, scores):
        tot[rider] = tot.get(rider, 0.0) + sc
    ranked = sorted(tot.items(), key=lambda kv: kv[1], reverse=True)
    print("\nv1 predicted GC top-20:")
    for i, (r, s) in enumerate(ranked[:20], 1):
        print(f"  {i:2d}. {r:<28} {s:.3f}")
    out_j = dict(res)
    fav = dict(out_j['favorite_separation']); fav['predicted_top5'] = [[str(a), float(b)] for a, b in fav['predicted_top5']]
    out_j['favorite_separation'] = fav
    out_j['_meta'] = {'variant': '2024 checkpoint 20240627-155334, b4df757 features, masked images, out-of-sample'}
    with open(os.path.join(OUT, 'v1_score.json'), 'w') as f:
        json.dump(out_j, f, indent=2)
    import csv
    with open(os.path.join(OUT, 'v1_pred_gc.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['rank', 'rider', 'gc_score'])
        for i, (r, s) in enumerate(ranked, 1):
            w.writerow([i, r, f'{s:.4f}'])
    print(f"\nwrote v1_score.json + v1_pred_gc.csv")


if __name__ == '__main__':
    main()
