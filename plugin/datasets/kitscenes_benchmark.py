"""KITScenes benchmark plumbing of the port: which conversion an info file is, the evaluation GT keyed on it,
predictions paired with the GT by token, and the kitscenes-map-eval submission of test mode.

The same file in the MapTracker, StreamMapNet and GlobalMapNet ports (``plugin/datasets/kitscenes_benchmark.py``).
Only numpy at import (the evaluation pool workers and the tools import it too); the start-up checks and the loader
registration call kitscenes-mmdet3d (:func:`check_dataset`, :func:`register_loaders`).

- **Labels key.** kitscenes-map-converter writes ``metadata.labels_id`` into every info file: a content hash of the
  split's labels and frames (tokens, GT elements, label semantics; the info files and the eval GT of a split share
  it), so it changes with any change of the labels or frames, and only then. :func:`labels_key` is
  ``labels_id:<id>[/frames_id:<id>]``; info files without ``labels_id`` are refused. A GT cache records the key it was collected for and is collected again when the key
  differs, so no cache survives a changed conversion unnoticed.
- **Start-up.** :func:`register_loaders` registers kitscenes-mmdet3d's loaders in the port's pipeline registry;
  :func:`check_dataset` runs kitscenes-mmdet3d's ``check_dataset`` (replayable pipeline, the images under
  ``data_root``, their sizes, image corrections, the deferred decoders installed) with the info file's metadata
  checked against the dataset (``check_infos``: format and version, the dataset's classes, its ROI, the ring
  cameras, the road frame).
- **Label recipe.** A config's top-level ``label_recipe`` (``"default"`` or ``"paper-v2.0.0"``) selects the label
  folder converted with that recipe; :func:`check_label_recipe` refuses infos of another recipe.
- **Scored frames.** The infos' ``metadata.eval_tokens`` (the converter's ``eval_frames`` rule: per scene every 4th
  frame index by default, the paper recipe every 4th sample of the val list) are the frames the evaluation and the
  submission are about (:func:`scored_tokens`); ``metadata.frames_id`` identifies them. The training is not
  affected.
- **Tokens.** Predictions are paired with the GT by sample token (``<scene>_<frame index:04d>``): a scored frame
  without a prediction is an error, predictions of other frames are ignored and counted (:func:`check_tokens`);
  a submission of other scored frames (``frames_id``) or, made on labelled infos, other labels (``labels_id``)
  is refused (:func:`check_submission`), as kitscenes-map-eval does.
- **Submission.** :func:`make_submission` builds a ``kitscenes-map-eval/map-pred`` document (kitscenes-map-eval
  ``kitscenes_map_eval.formats``) of every predicted frame (at least the scored ones): ``samples`` token -> class ->
  ``[{"points", "score"[, "track"]}]``, ``meta`` with ``classes``, ``roi``, ``ego_frame`` (the infos' frame,
  ``road``), ``dims`` (2: these models predict x, y), ``labels_id``, ``frames_id``, ``label_recipe``,
  ``has_labels``, ``split`` and the method.
"""

import json
import os
import pickle

import numpy as np

SUBMISSION_FORMAT = 'kitscenes-map-eval/map-pred'
SUBMISSION_VERSION = 1
SUBMISSION_FILE = 'submission_kitscenes.json'
TRACKS_SUBMISSION_FILE = 'submission_kitscenes_tracks.json'


LABEL_RECIPES = ('default', 'paper-v2.0.0')


def labels_key(ann_file, metadata):
    """The identity of the labels and scored frames of an info file: ``labels_id:<labels_id>[/frames_id:<frames_id>]``
    from its metadata (kitscenes-map-converter writes ``labels_id`` into every info file)."""
    labels_id = (metadata or {}).get('labels_id')
    if not labels_id:
        raise ValueError(f'{ann_file}: no metadata.labels_id; convert with kitscenes-map-converter')
    frames_id = metadata.get('frames_id')
    return f'labels_id:{labels_id}' + (f'/frames_id:{frames_id}' if frames_id else '')


def check_infos(ann_file, metadata, samples, test_mode):
    """Start-up checks of the converter's provenance keys (where the info file states them): ``num_samples`` equals
    the samples read, and label-free infos (``has_labels=False``: test splits) only feed a test-mode dataset (the
    inference), not a training or an evaluation-GT dataset."""
    metadata = metadata or {}
    n = metadata.get('num_samples')
    if n is not None and n != len(samples):
        raise ValueError(f'{ann_file}: metadata.num_samples is {n}, the file has {len(samples)} samples (a truncated '
                         'or edited info file?)')
    if not test_mode and metadata.get('has_labels', True) is False:
        raise ValueError(f'{ann_file}: infos without labels (has_labels=False, split {metadata.get("split")!r}): '
                         'inference only (tools/test.py --format-only writes the submission); no training or '
                         'evaluation on them')


def register_loaders(registry, framework='mmcv1'):
    """kitscenes-mmdet3d's loaders (``LoadMultiViewImagesFromKITScenes``, ``LoadAerialFromKITScenes``) of
    *framework* (``'mmcv1'`` / ``'mmcv2'``) in the port's *registry*."""
    import kitscenes_mmdet3d as ksm
    return ksm.register_loaders(registry, framework=framework)


def check_dataset(dataset, pipeline):
    """At dataset construction (main process): kitscenes-mmdet3d's ``check_dataset`` for *dataset* (``data_root``,
    ``samples``, ``ann_file``, ``metadata``, ``cat2id``, ``roi_size``) and its *pipeline* (skipped if None): the
    pipeline replayable with deferred decoding, the first sample's images under ``data_root`` with the info's sizes,
    no camera with an image correction, the deferred decoders installed; the metadata: converter format and
    version, every class of the dataset in the file (any order: the ports read the annotation by class name), the
    file's ROI equal to the dataset's, the ring cameras in the API's order, the road frame. Returns its result."""
    if pipeline is None:
        return None
    import kitscenes_mmdet3d as ksm
    md = getattr(dataset, 'metadata', None) or {}
    have = list(md.get('classes') or [])
    classes = sorted(dataset.cat2id, key=lambda c: have.index(c) if c in have else len(have))
    return ksm.check_dataset(dataset.data_root, dataset.samples, pipeline, what=dataset.ann_file, metadata=md,
                             classes=classes, roi=tuple(dataset.roi_size), ego_frame='road')


def check_label_recipe(ann_file, metadata, label_recipe):
    """Refuse infos of another label recipe than the config's ``label_recipe`` (None: not checked)."""
    if label_recipe is None:
        return
    if label_recipe not in LABEL_RECIPES:
        raise ValueError(f'label_recipe {label_recipe!r}: expected one of {LABEL_RECIPES}')
    have = (metadata or {}).get('label_recipe')
    if have is None:
        raise ValueError(f'{ann_file}: no metadata.label_recipe; convert with kitscenes-map-converter')
    if have != label_recipe:
        raise ValueError(f'{ann_file}: infos of label recipe {have!r}, the config asks for {label_recipe!r}: set '
                         f'label_recipe = {have!r} in the config, or point it at infos converted with '
                         f'kitscenes-map-converter --labels {label_recipe} (docs/kitscenes.md, "Reproducing the paper")')


def scored_tokens(dataset):
    """The scored frames of *dataset*'s infos (``metadata.eval_tokens``, in order); each must be a sample."""
    md = getattr(dataset, 'metadata', None) or {}
    tokens = md.get('eval_tokens')
    if tokens is None:
        raise ValueError(f'{dataset.ann_file}: no metadata.eval_tokens (the scored frames); convert with '
                         'kitscenes-map-converter')
    have = {s['token'] for s in dataset.samples}
    missing = [t for t in tokens if t not in have]
    if missing:
        raise ValueError(f'{dataset.ann_file}: {len(missing)} of the {len(tokens)} scored frames (metadata.eval_tokens, '
                         f'{md.get("eval_frames")}) are not samples of these infos (e.g. {missing[0]}); the model '
                         'predicts the frames of its infos only')
    return list(tokens)


def load_gt_cache(path, key):
    """The GT cached in *path* for *key*, or None (no file, or a cache for another key)."""
    if path is None or not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        cache = pickle.load(f)
    if not isinstance(cache, dict) or cache.get('labels_key') != key:
        old = cache.get('labels_key') if isinstance(cache, dict) else None
        print(f'GT cache {path} is for {old!r}, the eval infos are {key!r}: collecting the GT again')
        return None
    print(f'loading cached gts from {path} ({key})')
    return cache['gts']


def save_gt_cache(path, key, gts):
    if path is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump({'labels_key': key, 'gts': gts}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    print(f'saving gt to {path} ({key})')


def check_tokens(gt_tokens, pred_tokens, what):
    """Every scored frame (GT token) needs a prediction; predictions of other frames are ignored. Returns how many."""
    gt_tokens, pred_tokens = set(gt_tokens), set(pred_tokens)
    missing, extra = sorted(gt_tokens - pred_tokens), len(pred_tokens - gt_tokens)
    if missing:
        raise ValueError(f'{what}: {len(missing)} of the {len(gt_tokens)} scored frames have no prediction, e.g. '
                         f'{missing[:3]} (predictions of other infos, another conversion or another split?)')
    if extra:
        print(f'{what}: {extra} predicted frames are not scored (not in the eval GT / eval_tokens): ignored')
    return extra


def check_submission(pred_meta, dataset, what):
    """Refuse predictions of other scored frames (``frames_id``) or, made on labelled infos, of other labels
    (``labels_id``) than *dataset*'s infos, where both state them."""
    pred_meta, md = pred_meta or {}, getattr(dataset, 'metadata', None) or {}
    a, b = pred_meta.get('frames_id'), md.get('frames_id')
    if a and b and a != b:
        raise ValueError(f'{what}: the predictions are for the scored frames {a} (frames_id), the evaluation GT for '
                         f'{b}: other eval frames (another label recipe or conversion)')
    a, b = pred_meta.get('labels_id'), md.get('labels_id')
    if pred_meta.get('has_labels', True) and a and b and a != b:
        raise ValueError(f'{what}: the predictions were made on infos with labels_id {a}, the evaluation GT is '
                         f'labels_id {b}: another conversion of the labels or frames; run the inference on the infos '
                         'of the GT')


def submission_meta(dataset, method):
    """The ``meta`` of a kitscenes-map-eval submission made on *dataset*'s infos."""
    md = getattr(dataset, 'metadata', None) or {}
    x, y = dataset.roi_size
    return {
        'method': method,
        'ego_frame': md.get('ego_frame', 'road'),
        'classes': list(dataset.cat2id),
        'roi': [-x / 2, -y / 2, x / 2, y / 2],
        'dims': 2,
        'labels_id': md.get('labels_id'),
        'frames_id': md.get('frames_id'),
        'eval_frames': md.get('eval_frames'),
        'label_recipe': md.get('label_recipe'),
        'split': md.get('split'),
        'has_labels': md.get('has_labels', True),
        'infos': os.path.basename(dataset.ann_file),
        'num_samples': len(dataset.samples),
    }


def make_submission(dataset, results, method, tracks=False):
    """A ``kitscenes-map-eval/map-pred`` document of *results* ``{token: {'vectors': [(N, 2) metres], 'scores': [...],
    'labels': [...][, 'track_ids': [...]]}}``: every predicted sample of *dataset* (a scored frame without a
    prediction is an error; frames outside the infos are left out)."""
    id2cat = {v: k for k, v in dataset.cat2id.items()}
    scored = set(scored_tokens(dataset))
    missing = sorted(scored - set(results))
    if missing:
        raise ValueError(f'submission of {dataset.ann_file}: {len(missing)} scored frames without a prediction, '
                         f'e.g. {missing[:3]}')
    tokens = [s['token'] for s in dataset.samples if s['token'] in results]
    samples = {}
    for token in tokens:
        r = results[token]
        per_class = {name: [] for name in dataset.cat2id}
        for i, (vec, score, label) in enumerate(zip(r['vectors'], r['scores'], r['labels'])):
            pts = [[float(p[0]), float(p[1])] for p in _as_points(vec)]
            if len(pts) < 2:
                continue
            inst = {'points': pts, 'score': float(score)}
            if tracks:
                inst['track'] = int(r['track_ids'][i])
            per_class[id2cat[int(label)]].append(inst)
        samples[token] = per_class
    meta = submission_meta(dataset, method)
    if tracks:
        meta['tracks'] = 'predicted track IDs, per scene (C-mAP: kitscenes-map-eval --consistency)'
    return {'format': SUBMISSION_FORMAT, 'version': SUBMISSION_VERSION, 'meta': meta, 'samples': samples}


def _as_points(vec):
    return np.asarray(vec, dtype=np.float64).reshape(-1, 2)


def write_submission(doc, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f)
    print(f'saving the kitscenes-map-eval submission to {path} ({len(doc["samples"])} samples)')
    return path


def num_samples(ann_file):
    """``metadata.num_samples`` of an info file, else ``len(samples)``; None if the file does not exist. The
    KITScenes configs size their schedule with it (they carry a copy of this function: a config cannot import the
    plugin)."""
    if not os.path.exists(ann_file):
        return None
    with open(ann_file, 'rb') as f:
        infos = pickle.load(f)
    return infos.get('metadata', {}).get('num_samples') or len(infos['samples'])


def check_schedule(cfg, datasets, world_size, log=print):
    """Before training: the schedule of a KITScenes config (``num_train_samples``, read from the train infos when the
    config is parsed) must match the training dataset, and the GPUs and batch size it assumes are reported."""
    ds = datasets[0] if isinstance(datasets, (list, tuple)) else datasets
    missing = object()
    n = cfg.get('num_train_samples', missing)
    if n is missing or not getattr(ds, 'is_kitscenes', False):
        return
    if n is None:
        raise ValueError(f'the config sizes its schedule from the train infos, which did not exist when it was read '
                         f'({cfg.get("train_infos")}): set ann_root in the config')
    if n != len(ds):
        raise ValueError(f'the schedule of the config is sized for {n} train samples ({cfg.get("train_infos")}), the '
                         f'training dataset {ds.ann_file} has {len(ds)}: set ann_root in the config (the schedule '
                         'follows it), not data.train.ann_file alone')
    per_iter = world_size * cfg.data.samples_per_gpu
    max_iters = cfg.runner.get('max_iters')
    if max_iters:
        log(f'KITScenes schedule: {n} train samples, {max_iters} iterations of {per_iter} samples '
            f'({world_size} GPU(s) x {cfg.data.samples_per_gpu}) = {max_iters * per_iter / n:.2f} epochs'
            + ('' if cfg.get('num_gpus') in (None, world_size) else
               f' (the config assumes {cfg.num_gpus} GPUs: set num_gpus to keep its {cfg.get("num_epochs")} epochs)'))
