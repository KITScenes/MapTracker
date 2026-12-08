"""Check MapTracker's mAP and C-mAP on KITScenes with the GT itself as the predictions (CPU, no model).

    python tools/kitscenes/check_eval.py plugin/configs/maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage3_joint_finetune.py \
        --ann-root /infos/streammapnet/ --out-dir /tmp/eval_check

1. mAP (plugin/datasets/evaluation/vector_eval.py, the evaluation of tools/test.py --eval): the val GT of the
   eval_config (VectorizeMap with simplify=True, 2D) as a submission with score 1 -> AP = 1 for every class.
2. C-mAP (tools/tracking/calculate_cmap.py): the same predictions with the GT track IDs as their global IDs
   (pos_predictions.pkl, as MapTracker writes it) -> C-mAP = 1; then with the IDs of two dividers swapped in one
   frame -> C-mAP < 1 while mAP stays 1.
3. tools/tracking/prepare_pred_tracks.py (MapTracker's IoU-based tracking of predictions, for methods that do not
   track) on the GT submission, then calculate_cmap: shows how often the IoU-based IDs disagree with the converter's
   ID-based GT tracks (elements that leave the box and come back keep their GT ID).

Writes only into --out-dir (the submission files and a copy of the config with the info paths). Exit status 1 if
a check fails.
"""

import argparse
import copy
import os
import pickle
import re
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)

FAILED = []


def check(ok, msg):
    print(('OK   ' if ok else 'FAIL ') + msg)
    if not ok:
        FAILED.append(msg)
    return ok


def interp(vec, n):
    from shapely.geometry import LineString
    line = LineString(vec)
    return np.array([list(line.interpolate(d).coords) for d in np.linspace(0, line.length, n)]).reshape(n, -1)[:, :2]


def run_cmap(config, result_path):
    """tools/tracking/calculate_cmap.py; returns (per-class APs, mean)."""
    out = subprocess.run([sys.executable, 'tools/tracking/calculate_cmap.py', config, '--result_path', result_path],
                         cwd=REPO, capture_output=True, text=True)
    text = out.stdout + out.stderr
    if out.returncode:
        print(text[-3000:])
        raise RuntimeError(f'calculate_cmap.py failed ({out.returncode})')
    cat = re.search(r'Category mean AP (\{.*\})', text)
    mean = re.search(r'mean AP\s+([0-9.eE+-]+)', text)
    return (eval(cat.group(1)) if cat else None), (float(mean.group(1)) if mean else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('config')
    parser.add_argument('--ann-root', required=True, help='folder of kitscenes_stream_infos_val.pkl (+ _gt_tracks.pkl)')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--workers', type=int, default=4, help='processes of the AP computation')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(REPO)

    import mmcv
    from mmcv import Config
    cfg = Config.fromfile(args.config)
    import plugin  # noqa: F401
    from mmdet3d.datasets import build_dataset
    from plugin.datasets.evaluation.vector_eval import VectorEvaluate

    val = os.path.join(os.path.abspath(args.ann_root), 'kitscenes_stream_infos_val.pkl')
    for c in (cfg.eval_config, cfg.match_config, cfg.data.val, cfg.data.test):
        c.ann_file = val
    config = os.path.join(os.path.abspath(args.out_dir), 'eval_check_config.py')
    cfg.dump(config)

    ds = build_dataset(cfg.eval_config)
    tracks = ds.load_gt_tracks()
    print(f'eval GT: {len(ds)} samples, {len(ds.scene_name2idx)} scenes')

    # 1. mAP with the GT as predictions
    results, gt_vectors = {}, {}
    for i in range(len(ds)):
        d = ds[i]
        token = d['img_metas'].data['token']
        vec = d['vectors'].data
        gt_vectors[token] = vec
        r = {'vectors': [], 'scores': [], 'labels': []}
        for label, lines in vec.items():
            for line in lines:
                r['vectors'].append(interp(line, 20))
                r['scores'].append(1.0)
                r['labels'].append(label)
        results[token] = r
    sub = os.path.join(args.out_dir, 'submission_vector.json')
    mmcv.dump({'meta': cfg.meta, 'results': results}, sub)
    ev = VectorEvaluate(cfg.eval_config, n_workers=args.workers)
    res = ev.evaluate(sub)
    check(all(abs(v - 1.0) < 1e-6 for v in res.values()), f'mAP of the GT as predictions: {res}')

    # 2. C-mAP with the GT track IDs as the predicted global IDs
    pos = []
    for scene, idx in ds.scene_name2idx.items():
        for local_idx, i in enumerate(idx):
            token = ds.samples[i]['token']
            ids = tracks[scene]['instance_ids'][local_idx]
            r = {'vectors': [], 'labels': [], 'scores': [], 'global_ids': [], 'scene_name': scene,
                 'local_idx': local_idx, 'meta': {'token': token, 'scene_name': scene}}
            for label, lines in gt_vectors[token].items():
                for k, line in enumerate(lines):
                    r['vectors'].append(interp(line, 20).reshape(-1))
                    r['labels'].append(label)
                    r['scores'].append(1.0)
                    r['global_ids'].append(label * 100000 + ids[label][k])
            r['vectors'] = np.array(r['vectors'])
            pos.append(r)
    pos_path = os.path.join(args.out_dir, 'pos_predictions.pkl')
    with open(pos_path, 'wb') as f:
        pickle.dump(pos, f)
    cat, mean = run_cmap(config, pos_path)
    check(mean is not None and abs(mean - 1.0) < 1e-6, f'C-mAP of the GT with the GT track IDs: {mean} {cat}')

    # ... and with two divider IDs swapped in one frame (the second frame with >= 2 dividers)
    bad = copy.deepcopy(pos)
    for r in bad:
        div = [k for k, l in enumerate(r['labels']) if l == 1]
        if r['local_idx'] > 0 and len(div) >= 2:
            a, b = div[:2]
            r['global_ids'][a], r['global_ids'][b] = r['global_ids'][b], r['global_ids'][a]
            print(f'swapped the IDs of two dividers in {r["meta"]["token"]}')
            break
    bad_path = os.path.join(args.out_dir, 'pos_predictions_swapped.pkl')
    with open(bad_path, 'wb') as f:
        pickle.dump(bad, f)
    cat_b, mean_b = run_cmap(config, bad_path)
    check(mean_b is not None and mean_b < 1.0 and abs(cat_b['ped_crossing'] - 1) < 1e-6 and cat_b['divider'] < 1,
          f'C-mAP with two divider IDs swapped in one frame: {mean_b} {cat_b} (< 1 for dividers only)')

    # 3. MapTracker's IoU-based tracking of the (GT) predictions against the ID-based GT tracks
    out = subprocess.run([sys.executable, 'tools/tracking/prepare_pred_tracks.py', config, '--result_path', sub],
                         cwd=REPO, capture_output=True, text=True)
    if out.returncode:
        print((out.stdout + out.stderr)[-3000:])
    check(out.returncode == 0, 'prepare_pred_tracks.py on the GT submission')
    if out.returncode == 0:
        cat_i, mean_i = run_cmap(config, sub.replace('submission_vector.json', 'pos_predictions_5.pkl'))
        print(f'INFO C-mAP of the GT with MapTracker\'s IoU-based prediction tracks: {mean_i} {cat_i} (below 1 where '
              'the IoU-based IDs restart, e.g. an element that leaves the box and comes back keeps its GT ID)')

    print(f'\n{"all checks passed" if not FAILED else f"{len(FAILED)} CHECK(S) FAILED"}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
