"""Check the KITScenes data pipeline of MapTracker on the CPU (no GPU, no model).

    python tools/kitscenes/check_pipeline.py plugin/configs/maptracker/kitscenes/maptracker_kitscenes_5frame_span10_stage2_warmup.py \\
        --data-root /data/kitscenes --zip-root /data/kitscenes_zip --ann-root /infos/streammapnet/ \\
        --eval-json /infos/eval/kitscenes_map_gt_val.json

1. Builds the train and val datasets of the config from the infos and GT tracks (start-up checks included) and
   checks the sequences: scenes, camera order, sequence groups, local indices, the history frames of multi-frame
   training stay in the scene of the current frame (also at the start of a scene), GT and track counts, the GT
   track IDs of every frame (``KITScenesDataset.load_gt_tracks``).
2. Runs the train pipeline (resize, photometric distortion, normalize, pad; the history frames too) and the val
   pipeline on a few samples with img_decoder="cpu" and with deferred decoding ("dali"), the latter decoded and
   replayed on the CPU (OpenCV's decoder "cv2" to isolate the replay, and DALI's CPU decoder), with the same random
   draws, and compares images, camera matrices, shapes, GT and track IDs.
3. img_decoder="cpu" against MapTracker's own file loader (LoadMultiViewImagesFromFiles) on the extracted copy:
   must be identical.
4. The extracted root against the zip root (--zip-root): identical images and JPEG bytes.
5. The GT of the infos against the kitscenes-map-eval GT JSON (--eval-json), same tokens: same points.
6. A pipeline the deferred path cannot replay is refused at start-up; samples without GT are refused for training.

Exit status 1 if a check fails. Writes nothing but a temporary copy of the train infos (removed again).
"""

import argparse
import copy
import json
import os
import pickle
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

#: One normalised unit is one grey level in MapTracker's configs (std = 1, caffe-style mean subtraction).
GREY = 1.0

FAILED = []
LABEL_RECIPE = None  # the label recipe of the infos under test (main: from the train infos' metadata)


def check(ok, msg):
    print(('OK   ' if ok else 'FAIL ') + msg)
    if not ok:
        FAILED.append(msg)
    return ok


def build(cfg_ds, **overrides):
    from mmdet3d.datasets import build_dataset
    c = copy.deepcopy(cfg_ds)
    if LABEL_RECIPE is not None and 'label_recipe' in c:
        c['label_recipe'] = LABEL_RECIPE  # check the infos of either recipe with the same config
    c.update(overrides)
    return build_dataset(c)


def set_decoder(pipeline, decoder):
    out = copy.deepcopy(pipeline)
    for t in out:
        if t['type'] == 'LoadMultiViewImagesFromKITScenes':
            t['img_decoder'] = decoder
    return out


def frames(data):
    """The frame dicts of a sample: the history frames (multi-frame training), then the current one."""
    return list(data.get('all_prev_data', [])) + [data]


def decode(img, decoder):
    """Deferred images of one frame -> (N, 3, H, W) tensor on the CPU, with *decoder* ('dali' / 'cv2')."""
    from plugin.datasets import kitscenes_loading
    img = copy.deepcopy(img)
    for v in img:
        v.decoder = decoder
    return kitscenes_loading.decode_deferred_images([img], 'cpu')[0]


def compare_images(a, b, what, mean_limit, max_limit, share_limit=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return check(False, f'{what}: shapes {a.shape} vs {b.shape}')
    d = np.abs(a - b) / GREY
    share = float((d > 1).mean())
    ok = d.mean() <= mean_limit and d.max() <= max_limit and (share_limit is None or share <= share_limit)
    return check(ok, f'{what}: shape {a.shape}, |diff| in grey levels: mean {d.mean():.2e}, max {d.max():.3g}, '
                     f'{share:.2e} of the values above 1 (limits: mean {mean_limit:g}, max {max_limit:g}'
                     f'{"" if share_limit is None else f", share {share_limit:g}"})')


def same_meta(m1, m2, what):
    keys = ['token', 'scene_name', 'sample_idx', 'img_shape', 'ego2global_translation', 'ego2global_rotation',
            'ego2img', 'local_idx']
    bad = []
    for k in keys:
        if (k in m1) != (k in m2):
            bad.append(k)
        elif k in m1:
            obj = k in ('token', 'scene_name')
            if not np.array_equal(np.asarray(m1[k], dtype=object if obj else None),
                                  np.asarray(m2[k], dtype=object if obj else None)):
                bad.append(k)
    return check(not bad, f'{what}: img_metas equal ({", ".join(k for k in keys if k in m1)})'
                          + (f'; differ: {bad}' if bad else ''))


def same_gt(d1, d2, what):
    if 'vectors' not in d1 and 'vectors' not in d2:  # test pipeline: images only
        return True
    v1, v2 = d1['vectors'].data, d2['vectors'].data
    ok = v1.keys() == v2.keys() and all(len(v1[k]) == len(v2[k]) and all(np.array_equal(x, y) for x, y in
                                                                          zip(v1[k], v2[k])) for k in v1)
    for key in ('semantic_mask', 'pv_mask'):
        if key in d1:
            ok &= bool((np.asarray(d1[key].data) == np.asarray(d2[key].data)).all())
    return check(ok, f'{what}: GT vectors and masks equal')


def num_gt(sample):
    return sum(len(v) for v in sample['annotation'].values())


def check_sequences(ds_train, ds_val):
    import kitscenes
    print('\n== sequences, cameras, GT and tracks')
    for name, ds in (('train', ds_train), ('val', ds_val)):
        scenes = list(ds.scene_name2idx)
        counts = {c: sum(len(s['annotation'].get(c, ())) for s in ds.samples) for c in ds.cat2id}
        empty = sum(1 for s in ds.samples if num_gt(s) == 0)
        print(f'{name}: {len(ds)} samples, {len(scenes)} scenes ({[len(ds.scene_name2idx[s]) for s in scenes]} '
              f'samples), GT elements {counts}, {empty} samples without GT')
        check(all(n > 0 for n in counts.values()), f'{name}: GT of every class present')
        cams = {tuple(s['cams']) for s in ds.samples}
        check(cams == {tuple(kitscenes.CAMERA_RING_NAMES)},
              f'{name}: cameras of every sample in kitscenes.CAMERA_RING_NAMES order {list(cams)[0]}')
        refs = ds.get_sample(0)['img_refs']
        check([r[2] for r in refs] == list(kitscenes.CAMERA_RING_NAMES), f'{name}: img_refs in that order')
        contiguous = all(idx == list(range(idx[0], idx[0] + len(idx))) for idx in ds.scene_name2idx.values())
        check(contiguous, f'{name}: the samples of a scene are consecutive')
        times = all(all(ds.samples[a]['timestamp'] < ds.samples[b]['timestamp'] for a, b in zip(idx, idx[1:]))
                    for idx in ds.scene_name2idx.values())
        check(times, f'{name}: samples of a scene in time order')
        firsts = [i for i, s in enumerate(ds.samples) if s['prev'] == -1]
        check(firsts == [idx[0] for idx in ds.scene_name2idx.values()],
              f'{name}: prev == -1 exactly at the {len(firsts)} scene starts')
        local_ok = all(ds.idx2scene[g] == (sc, l, len(idx)) for sc, idx in ds.scene_name2idx.items()
                       for l, g in enumerate(idx))
        check(local_ok, f'{name}: idx2scene gives (scene, local index, scene length)')
        tracks = ds.load_gt_tracks()  # raises if they do not match the samples
        n_tracks = {c: sum(len(set(t for ids in info['instance_ids'] for t in ids.get(l, {}).values()))
                           for info in tracks.values()) for c, l in ds.cat2id.items()}
        n_ids = {c: sum(len(ids.get(l, {})) for info in tracks.values() for ids in info['instance_ids'])
                 for c, l in ds.cat2id.items()}
        check(n_ids == counts and all(n_tracks[c] <= counts[c] for c in counts),
              f'{name}: GT tracks checked against the samples: {n_tracks} tracks (summed over scenes) for the '
              f'{n_ids} GT elements')
    flags = ds_val.flag
    check(len(set(flags.tolist())) == len(ds_val.scene_name2idx) and
          all(len(set(flags[idx].tolist())) == 1 for idx in ds_val.scene_name2idx.values()),
          f'val: one sequence group per scene ({len(set(flags.tolist()))} groups, seq_split_num=1)')
    # multi-frame sampling: the history frames stay in the scene, before the current frame; GT IDs per frame
    print(f'train: multi_frame={ds_train.multi_frame}, sampling_span={ds_train.sampling_span}, '
          f'seq_split_num={ds_train.seq_split_num}')
    bad, probe = [], []
    for idx in ds_train.scene_name2idx.values():
        probe += [idx[0], idx[1], idx[len(idx) // 2], idx[-1]]
    state = np.random.get_state()
    np.random.seed(0)
    for g in probe:
        scene = ds_train.samples[g]['scene_name']
        lidx = g - ds_train.scene_name2idx[scene][0]
        if ds_train.get_sample(g)['sample_idx'] != g:
            bad.append(('sample_idx', g))
        # the sampling of BaseMapDataset.__getitem__, without the image pipeline
        span = max(ds_train.sampling_span, ds_train.multi_frame)
        prev = sorted(np.random.choice(span, ds_train.multi_frame - 1, replace=False).tolist())
        prev = [max(lidx - span + x, 0) for x in prev]
        info = ds_train.matching_meta[scene]
        for p in prev + [lidx]:
            gidx = ds_train.scene_name2idx[scene][p]
            s = ds_train.samples[gidx]
            if s['scene_name'] != scene or p > lidx:
                bad.append((g, p))
            ids = info['instance_ids'][p]
            for c, l in ds_train.cat2id.items():
                if [ids[l][i] for i in range(len(s['annotation'][c]))] != list(s['annotation_track_ids'][c]):
                    bad.append((g, p, c))
    np.random.set_state(state)
    check(not bad, f'train: history frames of {len(probe)} probes (scene starts, ends, middles) in the scene and '
                   f'before the current frame, GT track IDs aligned' + (f'; bad: {bad[:5]}' if bad else ''))


def run_pipelines(ds_cpu, ds_def, indices, what):
    """Same seed -> same random draws in both; compare frame by frame."""
    from plugin.datasets.kitscenes_loading import is_deferred
    for idx in indices:
        np.random.seed(1234 + idx)
        d_cpu = ds_cpu[idx]
        np.random.seed(1234 + idx)
        d_def = ds_def[idx]
        fc, fd = frames(d_cpu), frames(d_def)
        check(len(fc) == len(fd), f'{what}[{idx}]: {len(fc)} frames (history + current)')
        for t, (a, b) in enumerate(zip(fc, fd)):
            tag = f'{what}[{idx}] frame {t} ({a["img_metas"].data["token"][-22:]})'
            check(is_deferred(b['img'].data) and b['img'].cpu_only,
                  f'{tag}: deferred images passed as DataContainer(DeferredJpegs, cpu_only=True), ops '
                  f'{[o[0] for o in b["img"].data[0].ops]}')
            same_meta(a['img_metas'].data, b['img_metas'].data, tag)
            same_gt(a, b, tag)
            ref = a['img'].data.numpy()
            # OpenCV decoder: the replay alone (resize / photometric / normalize / pad in torch vs OpenCV)
            compare_images(decode(b['img'].data, 'cv2').numpy(), ref, f'{tag}: replay (cv2 decode) vs cpu',
                           mean_limit=1e-3, max_limit=1.0, share_limit=1e-5)
            # DALI's CPU decoder (libjpeg-turbo) + replay: what img_decoder="dali" does, on the CPU
            compare_images(decode(b['img'].data, 'dali').numpy(), ref, f'{tag}: dali (CPU decoder) + replay vs cpu',
                           mean_limit=0.5, max_limit=8.0)
        if 'all_local2global_info' in d_cpu:
            ids_c = [x.data for x in d_cpu['all_local2global_info']]
            ids_d = [x.data for x in d_def['all_local2global_info']]
            check(ids_c == ids_d and len(ids_c) == len(fc), f'{what}[{idx}]: GT track IDs of the {len(ids_c)} frames '
                                                            'passed (all_local2global_info)')


def file_loader_pipeline(pipeline):
    out = copy.deepcopy(pipeline)
    for t in out:
        if t['type'] == 'LoadMultiViewImagesFromKITScenes':
            t.clear()
            t.update(type='LoadMultiViewImagesFromFiles', to_float32=True)
    return out


def check_file_loader(ds_cpu, pipeline_cfg, extracted_root, indices, what):
    """img_decoder='cpu' vs MapTracker's LoadMultiViewImagesFromFiles on the extracted copy (same seed)."""
    from mmdet3d.datasets.pipelines import Compose
    pipe = Compose(file_loader_pipeline(pipeline_cfg))
    for idx in indices:
        s = ds_cpu.samples[idx]
        inp = ds_cpu.get_sample(idx)
        inp['img_filenames'] = [os.path.join(extracted_root, 'data', s['split'], s['scene_id'], cam,
                                             f'{int(s["frame_idx"]):010d}.jpg') for cam in s['cams']]
        np.random.seed(99 + idx)
        ref = pipe(inp)
        np.random.seed(99 + idx)
        got = ds_cpu.pipeline(ds_cpu.get_sample(idx))
        same = np.array_equal(ref['img'].data.numpy(), got['img'].data.numpy())
        check(same, f'{what}[{idx}]: img_decoder="cpu" identical to MapTracker\'s file loader on the extracted copy '
                    f'(shape {tuple(got["img"].data.shape)})')
        same_meta(ref['img_metas'].data, got['img_metas'].data, f'{what}[{idx}] file loader vs cpu')


def check_zip(ds_ext, ds_zip, indices, what):
    from plugin.datasets.kitscenes_loading import image_bytes
    for idx in indices:
        np.random.seed(7 + idx)
        a = ds_ext.pipeline(ds_ext.get_sample(idx))
        np.random.seed(7 + idx)
        b = ds_zip.pipeline(ds_zip.get_sample(idx))
        check(np.array_equal(a['img'].data.numpy(), b['img'].data.numpy()),
              f'{what}[{idx}]: extracted root and zip root give identical images')
    s = ds_ext.samples[indices[0]]
    raw = [image_bytes(r, s['scene_id'], s['frame_idx'], c, verify=True, read_retry_s=0)
           for r in (ds_ext.data_root, ds_zip.data_root) for c in s['cams']]
    n = len(s['cams'])
    check(raw[:n] == raw[n:], f'{what}: JPEG bytes of the {n} cameras identical in both roots (CRC checked in the zips)')


def check_eval_json(ds_val, eval_json):
    print('\n== GT against the kitscenes-map-eval GT JSON')
    with open(eval_json) as f:
        gt = json.load(f)
    samples = gt['samples']
    n_tok, n_el, worst, missing = 0, 0, 0.0, []
    for s in ds_val.samples:
        tok = s['token']
        if tok not in samples:
            missing.append(tok)
            continue
        n_tok += 1
        for c in ds_val.cat2id:
            a = [np.asarray(p, np.float64) for p in s['annotation'].get(c, [])]
            b = [np.asarray(e['points'], np.float64) for e in samples[tok].get(c, [])]
            if len(a) != len(b):
                worst = np.inf
                continue
            for x, y in zip(a, b):
                n_el += 1
                worst = max(worst, float(np.abs(x - y).max()) if x.shape == y.shape else np.inf)
    check(not missing and worst <= 1e-3,
          f'val: GT of {n_tok} samples / {n_el} elements equals the eval JSON (max |diff| {worst:.2e} m)'
          f'{"; tokens missing in the JSON: " + str(len(missing)) if missing else ""}')
    meta = gt.get('meta', {})
    check(set(meta.get('classes', ())) >= set(ds_val.cat2id) and meta.get('ego_frame') == 'road',
          f'eval JSON meta: classes {meta.get("classes")}, ego_frame {meta.get("ego_frame")}, roi {meta.get("roi")}')


def check_refusals(cfg_ds, ann_file, data_root):
    from plugin.datasets.kitscenes_loading import UnsupportedTransformError
    pipe = set_decoder(cfg_ds.pipeline, 'dali')
    pipe.insert(3, dict(type='RandomFlip3D'))  # an image transform without a deferred implementation
    try:
        build(cfg_ds, pipeline=pipe, ann_file=ann_file, data_root=data_root)
        check(False, 'deferred pipeline with an unsupported transform was accepted')
    except UnsupportedTransformError as exc:
        check(True, f'deferred pipeline with an unsupported transform refused at start-up: {exc}'[:220])
    # a training info file with a sample without GT (MapTracker asserts GT in every sample)
    with open(ann_file, 'rb') as f:
        ann = pickle.load(f)
    for k in ann['samples'][3]['annotation']:
        ann['samples'][3]['annotation'][k] = []
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, os.path.basename(ann_file))
    with open(path, 'wb') as f:
        pickle.dump(ann, f)
    try:
        build(cfg_ds, ann_file=path, data_root=data_root, matching=False)
        check(False, 'training infos with a sample without GT were accepted')
    except ValueError as exc:
        check('--keep-empty' in str(exc), f'training infos with a sample without GT refused: {exc}'[:220])
    finally:
        os.remove(path)
        os.rmdir(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('config')
    parser.add_argument('--data-root', required=True, help='extracted KITScenes root (also the file loader check)')
    parser.add_argument('--zip-root', help='the same scenes as release zips')
    parser.add_argument('--ann-root', required=True, help='folder of kitscenes_stream_infos_<split>.pkl')
    parser.add_argument('--eval-json', help='kitscenes_map_gt_val.json of the converter')
    parser.add_argument('--samples', type=int, default=2, help='samples per split for the image comparisons')
    args = parser.parse_args()

    from mmcv import Config
    cfg = Config.fromfile(args.config)
    import plugin  # noqa: F401  (registers the transforms)
    import plugin.datasets.kitscenes_dataset  # noqa: F401
    from plugin.datasets.kitscenes_loading import source
    import kitscenes
    print(source(), '| kitscenes API from', kitscenes.__file__)

    ann = lambda split: os.path.join(args.ann_root, f'kitscenes_stream_infos_{split}.pkl')  # noqa: E731
    global LABEL_RECIPE
    with open(ann('train'), 'rb') as f:
        LABEL_RECIPE = (pickle.load(f).get('metadata') or {}).get('label_recipe')
    print('label recipe of the infos:', LABEL_RECIPE)
    tr, va = cfg.data.train, cfg.data.test
    print('\n== datasets (start-up checks: pipeline, image access, tracks)')
    ds_train = build(tr, ann_file=ann('train'), data_root=args.data_root, pipeline=set_decoder(tr.pipeline, 'cpu'))
    ds_train_def = build(tr, ann_file=ann('train'), data_root=args.data_root, pipeline=set_decoder(tr.pipeline, 'dali'))
    ds_val = build(va, ann_file=ann('val'), data_root=args.data_root, pipeline=set_decoder(va.pipeline, 'cpu'),
                   eval_config=None)
    ds_val_def = build(va, ann_file=ann('val'), data_root=args.data_root, pipeline=set_decoder(va.pipeline, 'dali'),
                       eval_config=None)
    check(True, f'train {len(ds_train)} / val {len(ds_val)} samples built (cpu and dali pipelines)')

    check_sequences(ds_train, ds_val)

    def picks(ds):
        scenes = list(ds.scene_name2idx.values())
        return [scenes[0][0], scenes[-1][len(scenes[-1]) // 2]][:args.samples]

    print('\n== images: img_decoder="cpu" vs deferred ("dali") replayed on the CPU')
    run_pipelines(ds_train, ds_train_def, picks(ds_train), 'train')
    run_pipelines(ds_val, ds_val_def, picks(ds_val), 'val')

    print('\n== images: img_decoder="cpu" vs MapTracker\'s file loader (extracted copy)')
    check_file_loader(ds_train, set_decoder(tr.pipeline, 'cpu'), args.data_root, picks(ds_train), 'train')
    check_file_loader(ds_val, set_decoder(va.pipeline, 'cpu'), args.data_root, picks(ds_val), 'val')

    if args.zip_root:
        print('\n== images: extracted root vs zip root')
        ds_val_zip = build(va, ann_file=ann('val'), data_root=args.zip_root, pipeline=set_decoder(va.pipeline, 'cpu'),
                           eval_config=None)
        single = dict(multi_frame=False, matching=False, pipeline=set_decoder(tr.pipeline, 'cpu'))
        ds_train_zip = build(tr, ann_file=ann('train'), data_root=args.zip_root, **single)
        ds_train_single = build(tr, ann_file=ann('train'), data_root=args.data_root, **single)
        check_zip(ds_val, ds_val_zip, picks(ds_val), 'val')
        check_zip(ds_train_single, ds_train_zip, picks(ds_train), 'train')

    if args.eval_json:
        check_eval_json(ds_val, args.eval_json)

    print('\n== start-up refusals')
    check_refusals(tr, ann('train'), args.data_root)

    print(f'\n{"all checks passed" if not FAILED else f"{len(FAILED)} CHECK(S) FAILED"}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
