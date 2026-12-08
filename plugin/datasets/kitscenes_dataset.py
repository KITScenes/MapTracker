import pickle

import mmcv
from mmdet.datasets import DATASETS
from mmdet.datasets.builder import PIPELINES
from shapely.geometry import LineString

from . import kitscenes_benchmark as ksb
from .argo_dataset import AV2Dataset
from .kitscenes_loading import sample_inputs

ksb.register_loaders(PIPELINES, framework='mmcv1')  # kitscenes-mmdet3d's loaders, under their names


@DATASETS.register_module()
class KITScenesDataset(AV2Dataset):
    """KITScenes from kitscenes-map-converter's StreamMapNet infos (``kitscenes_stream_infos_<split>.pkl``) and GT
    tracks (``..._gt_tracks.pkl`` next to them, read with ``matching=True``).

    The GT is the infos' ``annotation`` (road frame, already cropped to the ROI; no AV2 maps), the images are read
    through the kitscenes API (``LoadMultiViewImagesFromKITScenes``). The infos hold every ``--stream-interval``-th
    frame of a scene and the tracks index into exactly these samples: keep ``interval=1``.

    The evaluation (``VectorEvaluate``, ``tools/tracking/calculate_cmap.py``) recognises the dataset by
    ``is_kitscenes`` (not by the file name), scores the infos' ``metadata.eval_tokens``, keys its GT on ``labels_key``
    (the infos' ``labels_id`` / ``frames_id``; ``kitscenes_benchmark``) and pairs the
    predictions with it by token.
    ``format_results`` also writes the kitscenes-map-eval submission (``submission_kitscenes.json``, and the
    tracked positive predictions ``submission_kitscenes_tracks.json`` for C-mAP); with label-free test infos
    (``metadata.has_labels = False``) that is all test mode does (``tools/test.py --format-only``).

    Args:
        data_root (str): KITScenes release root (``data/<split>/<scene>``, extracted or zips).
        label_recipe (str | None): The label recipe the infos must be converted with (the configs' top-level
            ``label_recipe``: ``"default"`` or ``"paper-v2.0.0"``); None: not checked.
        gt_cache_file (str | None): Where the evaluation caches the GT it collects. None (default): not cached.
            A cache records the ``labels_key`` it was collected for and is collected again for other infos or a
            new conversion (MapTracker's ``./tmp_gts_<name>_<roi>.pkl`` in the working directory was reused).
        **kwargs: see :class:`BaseMapDataset`.
    """

    is_kitscenes = True  # what the evaluation checks (no file-name switches)

    def __init__(self, data_root, gt_cache_file=None, label_recipe=None, **kwargs):
        self.data_root = data_root
        self.gt_cache_file = gt_cache_file
        self.label_recipe = label_recipe
        self._train = not kwargs.get('test_mode', False)
        super().__init__(**kwargs)
        if self.multi_frame and self._train:
            # MapTracker.batch_data asserts GT in every sample of a batch (history frames included)
            empty = [s['token'] for s in self.samples if not any(len(v) for v in s['annotation'].values())]
            if empty:
                raise ValueError(f'{self.ann_file}: {len(empty)} samples without GT (e.g. {empty[0]}); MapTracker '
                                 'trains on samples with GT only: convert without --keep-empty (drop-empty is the '
                                 'converter default)')
        # kitscenes-mmdet3d's start-up checks: replayable pipeline, the images under data_root, decoders, the
        # info file's metadata against this dataset (mmdet3d's Collect3D counts as image-free)
        ksb.check_dataset(self, self.pipeline)

    def load_annotations(self, ann_file):
        ann = mmcv.load(ann_file)
        self.metadata = ann.get('metadata', {})
        self.labels_key = ksb.labels_key(ann_file, self.metadata)
        self.labels_id = self.metadata['labels_id']
        self.has_labels = self.metadata.get('has_labels', True)
        # the labels of the GT tracks (test infos without labels may not state them)
        tracks_cat2id = self.metadata['cat2id'] if self.has_labels else self.metadata.get('cat2id', self.cat2id)
        if any(tracks_cat2id.get(name, label) != label for name, label in self.cat2id.items()):
            raise ValueError(f'cat2id {self.cat2id} differs from the labels of the GT tracks {tracks_cat2id}')
        ksb.check_infos(ann_file, self.metadata, ann['samples'], test_mode=not self._train)
        ksb.check_label_recipe(ann_file, self.metadata, self.label_recipe)
        self.id2map = {}  # the AV2 map extractor stays empty
        self.samples = ann['samples'][::self.interval]
        print(f'collected {len(self.samples)} samples from {ann_file} ({self.labels_key})')

    def format_results(self, results, denormalize=True, prefix=None, save_semantic=False):
        """MapTracker's ``submission_vector.json`` (+ ``pos_predictions.pkl``), with ``labels_id`` / ``labels_key``
        in its meta, and the kitscenes-map-eval submissions next to it: ``submission_kitscenes.json`` (every
        prediction, mAP) and ``submission_kitscenes_tracks.json`` (the positive predictions with MapTracker's
        track IDs, C-mAP). *prefix* defaults to the work dir (``tools/test.py --format-only`` passes none)."""
        prefix = prefix if prefix is not None else self.work_dir
        if prefix is None:
            raise ValueError('format_results needs a prefix or the dataset\'s work_dir')
        meta = self.meta
        self.meta = dict(meta, labels_id=self.labels_id, labels_key=self.labels_key)
        try:
            out_path = super().format_results(results, denormalize=denormalize, prefix=prefix,
                                              save_semantic=save_semantic)
        finally:
            self.meta = meta
        if self.meta['output_format'] != 'vector':
            return out_path
        import os.path as osp
        sub = mmcv.load(out_path)['results']
        ksb.write_submission(ksb.make_submission(self, sub, 'MapTracker'), osp.join(prefix, ksb.SUBMISSION_FILE))
        if not self.eval_semantic:
            tracked = self._tracked_results(results, denormalize)
            ksb.write_submission(ksb.make_submission(self, tracked, 'MapTracker', tracks=True),
                                 osp.join(prefix, ksb.TRACKS_SUBMISSION_FILE))
        return out_path

    def _tracked_results(self, results, denormalize):
        """The positive predictions with their global (track) IDs per token, in metres (as pos_predictions.pkl)."""
        import numpy as np
        roi_size = np.array(self.roi_size)
        origin = -roi_size / 2
        out = {}
        for pred in results:
            if pred is None:
                continue
            pos = pred['pos_results']
            n = len(pos['labels'])
            vecs = np.asarray(pos['vectors']).reshape(n, -1, 2) if n else np.zeros((0, 2, 2))  # none above the threshold
            if denormalize and n:
                vecs = vecs * roi_size + origin
            out[pred['token']] = {'vectors': list(vecs), 'scores': list(pos['scores']), 'labels': list(pos['labels']),
                                  'track_ids': list(pos['global_ids'])}
        return out

    def load_matching(self, matching_file):
        """The GT tracks for multi-frame training (``matching=True``), checked against the samples."""
        self.matching_meta = self.load_gt_tracks(matching_file)
        print(f'loaded matching meta for {len(self.matching_meta)} scenes')

    def load_gt_tracks(self, tracks_file=None):
        """The GT tracks (default ``ann_file[:-4] + '_gt_tracks.pkl'``), checked against the samples of this
        dataset: per scene, ``sample_ids`` are the dataset indices of its samples in order, and the IDs of each
        frame cover its GT elements in the order of ``annotation`` (the local index VectorizeMap keeps) and equal
        the infos' ``annotation_track_ids``. Used for training and by ``tools/tracking/calculate_cmap.py`` (C-mAP),
        so both see the tracks of exactly the samples evaluated.

        Returns:
            ``{scene_name: {"sample_ids": [...], "instance_ids": [{label: {local index: track id}}]}}``.
        """
        tracks_file = tracks_file or self.ann_file[:-4] + '_gt_tracks.pkl'
        with open(tracks_file, 'rb') as f:
            tracks = pickle.load(f)
        by_scene = {}
        for idx, sample in enumerate(self.samples):
            by_scene.setdefault(sample['scene_name'], []).append(idx)
        if set(tracks) != set(by_scene):
            raise ValueError(f'{tracks_file}: scenes differ from {self.ann_file} (tracks of other infos?)')
        for scene, info in tracks.items():
            if list(info['sample_ids']) != by_scene[scene] or len(info['instance_ids']) != len(by_scene[scene]):
                raise ValueError(f'{tracks_file}: the tracks of scene {scene} do not cover its samples in order '
                                 f'(interval={self.interval}: keep 1; tracks of other infos?)')
            for idx, ids in zip(info['sample_ids'], info['instance_ids']):
                sample = self.samples[idx]
                track_ids = sample.get('annotation_track_ids')
                for name, label in self.cat2id.items():
                    n = len(sample['annotation'].get(name, ()))
                    got = ids.get(label, {})
                    if sorted(got) != list(range(n)) or (
                            track_ids is not None and [got[i] for i in range(n)] != list(track_ids.get(name, ()))):
                        raise ValueError(f'{tracks_file}: sample {sample["token"]}, {name}: track IDs {got} do not '
                                         f'match its {n} GT elements / annotation_track_ids')
        return tracks

    def get_sample(self, idx):
        sample = self.samples[idx]
        k = sample_inputs(sample, self.data_root)
        # element order as in the infos: the GT tracks index into it
        map_geoms = {label: [LineString(pts) for pts in sample['annotation'].get(name, [])]
                     for name, label in self.cat2id.items()}
        return {
            'token': sample['token'],
            'img_refs': k['img_refs'],
            'img_root': k['img_root'],
            'cam_intrinsics': k['cam_intrinsics'],
            'cam_extrinsics': k['cam_extrinsics'],
            'ego2img': k['ego2img'],
            'map_geoms': map_geoms,
            'ego2global_translation': k['ego2global_translation'],
            'ego2global_rotation': k['ego2global_rotation'].tolist(),
            'sample_idx': sample['modified_sample_idx'],
            'scene_name': sample['scene_name'],
            'lidar_path': '',
        }
