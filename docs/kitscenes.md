# MapTracker on KITScenes

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | the three stages in `plugin/configs/maptracker/kitscenes/` (each inherits the AV2 newsplit 60 × 30 m config of its stage) |
| Cameras | the 6 ring cameras (3504 × 2272, JPEG), read through the [kitscenes API](https://github.com/KIT-MRT/kitscenes) by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d), from any copy of the release (zipped, extracted, half-size images) |
| Input | 480 × 736 per camera (aspect kept), as the AV2 60 × 30 m configs |
| Decoding | on the GPU with NVIDIA DALI (`img_decoder = 'dali'` in the configs); `'cpu'` decodes in the dataloader workers |
| ROI | 60 × 30 m around the ego vehicle |
| Classes | 3: `ped_crossing`, `divider`, `boundary` (the converter's MapTR grouping) |
| Labels | [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) `--profile benchmark`: StreamMapNet-style infos, every 4th frame index per scene (2.5 Hz), road frame (z = 0 on the road) |
| Label recipes | `default` (IMU-refined ego motion, exact cut at the ROI) or `paper-v2.0.0` (the paper's labels); `label_recipe` in the config, the converter's `--labels` |
| Splits | train / val of the default geo split `v2.0.0_default_geosplit`; test without labels (the test GT is not published: submissions go to the benchmark) |
| Schedule | MapTracker's AV2 schedule: 12 / 3 / 20 epochs (stages 1 / 2 / 3) |
| Tracks | ID-based GT tracks from the converter (`*_gt_tracks.pkl`) for training and C-mAP |
| Evaluation | mAP and C-mAP; [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) submissions (Chamfer AP, 2D: `--dims 2`, `--consistency` for C-mAP) |

## Where the code is

The port: `plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`, a subclass of `AV2Dataset` without the AV2
maps), the three stage configs in `plugin/configs/maptracker/kitscenes/` (each inherits the AV2 newsplit 60 x 30 m
config of its stage and changes only the data) and this page. Info files, GT and GT tracks come from
[kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the images are read through the
kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d) (installed,
see below) and decoded on the training GPU with NVIDIA DALI (`img_decoder`, below).

| What | Where |
| --- | --- |
| Dataset class | `plugin/datasets/kitscenes_dataset.py` |
| The only import of kitscenes-mmdet3d | `plugin/datasets/kitscenes_loading.py` (the installed package) |
| Deferred-image branches | `plugin/datasets/pipelines/transform.py` (resize, photometric distortion, normalize, pad), `formating.py` (`FormatBundleMap`) |
| Decoding on the GPU | `plugin/models/mapers/base_mapper.py` (`BaseMapper.forward`: current frame and the history frames) |
| Environment | `docker/kitscenes/Dockerfile` |
| Checks | `tools/kitscenes/check_pipeline.py` (data pipeline, CPU), `tools/kitscenes/check_eval.py` (mAP / C-mAP with the GT as predictions, CPU), `python -m kitscenes_mmdet3d.check` (GPU decoders) |

## Environment

Upstream MapTracker uses Python 3.8, torch 1.9, mmcv-full 1.6.0; the kitscenes API needs Python >= 3.9, so:
Python 3.9, torch 1.11.0+cu113, mmcv-full 1.7.0, mmdet 2.28.2, mmsegmentation 0.30.0, upstream mmdetection3d
v1.0.0rc6, numpy 1.23.5, shapely 1.8.5.post1, numba 0.56.4, networkx 2.5.1, av2 0.2.1, nuscenes-devkit 1.1.11,
`opencv-python==4.11.0.86` (mmcv-full otherwise pulls opencv 5 and numpy 2), `nvidia-dali-cuda110==1.50.0`
(`--extra-index-url https://pypi.nvidia.com`), the kitscenes API (`kitscenes[map]` 0.2.0) and kitscenes-mmdet3d 0.2.0.

The Docker image (build context: the repository root; `.dockerignore` keeps `.git`, data and work dirs out) installs
the pinned releases below (build args `KITSCENES_API_GIT`, `KITSCENES_GIT`, `KITSCENES_API_REF`, `KITSCENES_MMDET3D_REF`; a wheel or source
tree in the build context: `KITSCENES_API_REQ` / `KITSCENES_MMDET3D_REQ`):

```bash
docker build -f docker/kitscenes/Dockerfile -t maptracker:kitscenes .
```

`MAX_JOBS` (build arg, default 8) bounds the compiler processes. The image has the backbone's ImageNet weights in
`TORCH_HOME=/opt/torch_home`, the repository in `/workspace/maptracker` (`PYTHONPATH`) and works as an unprivileged
user (`--user $(id -u):$(id -g)`, `HOME=/tmp`). Other package versions without rebuilding: install their wheels
into a writable directory at start (`pip install --no-deps --target /tmp/site <wheels>`, `PYTHONPATH=/tmp/site:...`).

### Install (pinned releases)

The KITScenes packages come from their release tags: the API from github.com/KIT-MRT/kitscenes, the other packages from
github.com/KITScenes (`KITSCENES_GIT`). The training environment needs the API and kitscenes-mmdet3d:

```bash
KITSCENES_GIT=https://github.com/KITScenes
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-mmdet3d @ git+$KITSCENES_GIT/kitscenes-mmdet3d.git@v0.2.0"
# converting and checking submissions (any Python >= 3.9 environment, not necessarily the training one):
pip install "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0" \
    "kitscenes-map-eval @ git+$KITSCENES_GIT/kitscenes-map-eval.git@v0.2.0"
```

The port imports kitscenes-mmdet3d in one place, `plugin/datasets/kitscenes_loading.py` (`import kitscenes_mmdet3d as ksm`, the mmcv-1.x
loader from `kitscenes_mmdet3d.mmcv1`, the torch parts on first use; `source()` prints the version and path, the
image build runs it). Check the GPU decoders of an environment on real images (< 1 GB of GPU memory):

```bash
python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali   # or kitscenes-mmdet3d-check
```

## Convert

In any Python >= 3.9 environment with the kitscenes API and its map extra (lanelet2):

```bash
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0"
kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --workers 16
# -> datasets/kitscenes/streammapnet/kitscenes_stream_infos_{train,val}.pkl and ..._gt_tracks.pkl (every 4th frame: 2.5 Hz),
#    kitscenes_stream_infos_test.pkl (label-free), eval/ (kitscenes-map-eval GT)
```

The same layout in the MapTracker, StreamMapNet and GlobalMapNet ports: one converter run, train, val and test
infos side by side (`ann_root`).

- **No empty frames in train and val.** Frames without any GT element are left out (the converter's default,
  `--keep-empty` keeps them); this applies to train and val alike, and the converter's eval GT follows the same
  frames. MapTracker asserts GT in every sample of a batch (`MapTracker.py`, "make sure every sample has gts");
  the dataset refuses training infos with empty samples at start-up. The infos and the tracks drop the same
  frames, so the eval, match and test datasets (one val file) hold the same samples.
- **Test infos without labels.** For the splits without maps (`test`, `map_change_test`) the converter writes the
  same info files with empty GT and `metadata.has_labels = False` (all frames, no tracks, no eval GT). They only
  build test-mode datasets: inference and the submission (below), no training, no evaluation.
- **Provenance.** Every info file carries `metadata.labels_id` (a content hash of the split's labels and frames, shared
  with the split's eval GT; it changes with any change of them), `label_recipe`, `num_samples`, `drop_empty`, `has_labels`. The port keys its
  evaluation GT on `labels_id` (below) and sizes its schedule with `num_samples`.
- The GT tracks replace `tools/tracking/prepare_gt_tracks.py`: they are **ID-based** (the map element's identity,
  kept over gaps), stricter than MapTracker's IoU-based tracks; state "KITScenes ID-based tracks" with C-mAP numbers
  (converter README). The labels are the converter's `cat2id`; the dataset refuses a config whose `cat2id` differs.
  `KITScenesDataset.load_gt_tracks` checks the tracks against the samples (per scene the dataset's indices in
  order, per frame an ID for each GT element in the order of `annotation`, equal to `annotation_track_ids`); training
  (`matching=True`) and `tools/tracking/calculate_cmap.py` read them through it.
- The infos hold every 4th frame index per scene (2.5 Hz; as MapTracker on AV2). The tracks index
  into exactly these samples: keep `interval=1`.

## Train and evaluate

Set `data_root` (the KITScenes release root, extracted or zips) and `ann_root` in the three configs, then as for
AV2:

```bash
export NCCL_P2P_DISABLE=1   # on hosts where NCCL peer-to-peer hangs multi-GPU jobs silently
C=plugin/configs/maptracker/kitscenes/maptracker_kitscenes_5frame_span10
bash tools/dist_train.sh ${C}_stage1_bev_pretrain.py 8
bash tools/dist_train.sh ${C}_stage2_warmup.py 8         # load_from: stage 1's work_dirs/.../latest.pth
bash tools/dist_train.sh ${C}_stage3_joint_finetune.py 8 # load_from: stage 2's
bash tools/dist_test.sh ${C}_stage3_joint_finetune.py work_dirs/maptracker_kitscenes_5frame_span10_stage3_joint_finetune/latest.pth 8 --eval
# C-mAP (run from the repo root so that the config's custom_imports find the plugin)
PYTHONPATH=. python tools/tracking/prepare_pred_tracks.py ${C}_stage3_joint_finetune.py --result_path ${SUBMISSION_FILE} --cons_frames ${COMEBACK_FRAMES}
PYTHONPATH=. python tools/tracking/calculate_cmap.py ${C}_stage3_joint_finetune.py --result_path ${PRED_MATCHING_INFO}
```

- **Schedule.** MapTracker's AV2 epochs per stage: 12 (stage 1), 3 (stage 2), 20 (stage 3), evaluations and
  checkpoints every `num_epochs_interval` epochs as on AV2 (12 // 6, 3, 20 // 5). The iterations follow the train
  infos: each config reads `num_train_samples` from `ann_root`'s train infos when it is parsed
  (`metadata.num_samples`, else `len(samples)`) and computes `num_iters_per_epoch = num_train_samples // (num_gpus *
  batch_size)` with the stage's batch size. Training refuses to start when the training dataset has another size
  (`data.train.ann_file` changed with `--cfg-options` alone, or the infos were missing when the config was read: set
  `ann_root`) and logs the epochs the run makes; with other than `num_gpus` GPUs the iterations stay and the epochs
  change. The warm-ups (`warmup_iters=500` of the learning rate, `mem_warmup_iters=500` in stages 1 and 2) are AV2's
  iteration counts.
- **Evaluation GT.** The evaluation (`VectorEvaluate`, `tools/test.py --eval`, the eval hook; `calculate_cmap.py`)
  recognises KITScenes by `KITScenesDataset.is_kitscenes` and keys its GT on the infos' `labels_id`. It is collected from the infos each time; with `gt_cache_file` set in
  `eval_config` it is cached there together with that key and collected again when the key differs (a
  re-conversion). The predictions are paired with the GT by token: a GT frame without a prediction or a
  prediction of another frame is an error, and a submission made on infos of another `labels_id` is refused.
- **Single GPU:** the configs keep `SyncBN`: run single-GPU jobs through `tools/dist_train.sh <config> 1` too.

### Label recipe and scored frames

`label_recipe = 'default'` at the top of each config (or `'paper-v2.0.0'`) selects the converter output of that
recipe: `labels_out` (`./datasets/kitscenes`) for the default recipe, `labels_out + '_paper-v2.0.0'` for the paper recipe; set
`ann_root` explicitly to use another folder. The datasets refuse infos whose `metadata.label_recipe` differs. The
evaluation and the submission are about the infos' scored frames (`metadata.eval_tokens`, the converter's
`eval_frames` rule; `metadata.frames_id` identifies them): a scored frame without a prediction is an error,
predictions of other frames are ignored and counted, and a submission of other scored frames (`frames_id`) or
labels (`labels_id`) is refused. Infos without `eval_tokens` are refused.
Training is unaffected.

### Reproducing the paper

MapTracker was not in the paper; the switch still reproduces the paper's labels and evaluation frames: convert
with `kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes_paper-v2.0.0 --labels paper-v2.0.0` (lanelet2
`1.2.3+kitscenes3` exactly; poses only, the converter's own cut) and set `label_recipe = 'paper-v2.0.0'`. The paper
scores every 4th sample of the val list (`eval_frames` `list_stride` 4); the model must have predictions for those
frames, so the stream infos of that conversion must contain them (the evaluation refuses scored frames that are not
samples of its infos). The schedule stays MapTracker's AV2 schedule.

### Test mode: the KITScenes submission

`format_results` (called by `--eval` and `--format-only`) writes, next to MapTracker's `submission_vector.json`
and `pos_predictions.pkl`, two [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) map submissions
(`kitscenes-map-eval/map-pred`): `submission_kitscenes.json` with every prediction (mAP) and
`submission_kitscenes_tracks.json` with the positive predictions and MapTracker's global IDs as `track` (C-mAP, as
MapTracker's own C-mAP uses `pos_predictions.pkl`). Their `meta` states `classes`, `roi` (60 x 30 m), `ego_frame`
(`road`, the infos' frame), `dims: 2` (x, y), `labels_id`, `label_recipe` and `split`. For the test split, on the
label-free test infos:

```bash
bash tools/dist_test.sh ${C}_stage3_joint_finetune.py ${CHECKPOINT} 8 --format-only \
    --cfg-options data.test.ann_file=./datasets/kitscenes/streammapnet/kitscenes_stream_infos_test.pkl \
    --work-dir work_dirs/kitscenes_test
kitscenes-map-eval --pred work_dirs/kitscenes_test/submission_kitscenes.json        # format check, no GT
# val, with the GT: kitscenes-map-eval --gt <converter out>/eval/kitscenes_map_gt_val.json --pred ... --dims 2 [--consistency]
```

The predictions are 2D: score them with `--dims 2` (kitscenes-map-eval's default is 3D). The scored frames are
the infos' `metadata.eval_tokens` (the eval GT holds exactly these; by default the stream infos' frames, every 4th
frame index per scene): use the eval GT of the same conversion (the converter's defaults), with the same labels (kitscenes-map-eval refuses a
submission whose `meta.labels_id` / `label_recipe` differ from the GT's).

### CPU checks in docker

On a machine with GPUs, keep the checks off them: `docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --memory 16g
--cpus 8 ...` (`CUDA_VISIBLE_DEVICES=` alone does not hide the devices from the container), data mounted
read-only.

## Image loading and decoding (`img_decoder`)

`LoadMultiViewImagesFromKITScenes` reads each image with
`kitscenes.open(data_root).scene(scene_id).frame(frame_idx).image_bytes(camera)`: one info file works for every
copy of the release, extracted or zipped. The dataset checks at start-up that `data_root` gives the first sample's
image and that the pipeline can be replayed (`check_dataset_images`; mmdet3d's `Collect3D` counts as
image-free). The code defaults to `img_decoder="cpu"`; the KITScenes configs set `img_decoder = 'dali'` once at
the top, for all their pipelines:

| `img_decoder` | Dataloader workers | Model's GPU |
| --- | --- | --- |
| `'dali'` (the configs) | read the JPEG bytes, compute shapes and camera matrices, draw the photometric parameters | `BaseMapper.forward` decodes all images of the batch (current frame and the 4 history frames of multi-frame training; each frame in testing) with NVIDIA DALI and replays resize, photometric distortion, normalize, pad |
| `'cpu'` (fallback, code default) | decode with OpenCV and transform as upstream, bit for bit MapTracker's file loader | - |
| `'gpu'` | as `'dali'` | nvJPEG through `kitscenes.decode`; leaks GPU memory with CUDA < 11.6 (this cu113 stack): do not train with it |

Fall back to the CPU by setting `img_decoder = 'cpu'` in the config, or per run with `--cfg-options
data.train.pipeline.2.img_decoder=cpu data.val.pipeline.0.img_decoder=cpu data.test.pipeline.0.img_decoder=cpu`
(train pipeline: index 2, after `VectorizeMap` and `RasterizeMap`). With `'cpu'` budget 4-8 dataloader workers per
GPU (about 1 s of CPU per frame of 6 x 8 MP; 5 frames per training sample).

The replay keeps MapTracker's conventions: the fixed output size of `ResizeMultiViewImages` (K and `ego2img` scaled in
the workers, identical in all modes), its photometric distortion with `draw_photometric(..., swap=False)` (MapTracker
has the channel swap commented out, coin flip included, so no swap is drawn: the random stream stays the CPU
path's), caffe-style normalisation (mean BGR, std 1: one normalised unit is one grey level), padding bottom/right. The
images differ from the CPU path's by nvJPEG's rounding only (`kitscenes_mmdet3d.check`: mean 0.15 grey levels).

**Read retries.** A failed image read (network mount: expired Kerberos ticket, stale handle, a short
`PermissionError` of a GPFS mount) is retried with growing pauses before the error ends the training: the configs'
`read_retry_s = None` takes the environment variable `KITSCENES_READ_RETRY_S`, else 600 s (below the 30 min NCCL
timeout); `0` raises at once. Every retry and the recovery are logged as warnings by the worker. A missing image
(not-found while the data root can be listed) fails after three quick retries.

## Changes to shared code

- `fp16_dattn.py`: a stray `from turtle import forward` removed (needs tkinter).
- `vector_eval.py`, `tools/tracking/cmap_utils/data_utils.py`: KITScenes recognised by `is_kitscenes` (no file-name
  switch), its GT keyed on `labels_id` (`plugin/datasets/kitscenes_benchmark.py`, the same file in the three ports);
  the AP pool workers single-threaded (forked after multi-threaded torch work, as in `tools/test.py --eval` after
  the inference, they deadlocked in `torch.cdist`; also on AV2).
- `calculate_cmap.py`: the GT tracks from the dataset's `load_gt_tracks` when it has one; KITScenes predictions
  paired with the GT by token.
- `plugin/core/apis/mmdet_train.py`: the schedule check of the KITScenes configs (`check_schedule`).
- `transform.py`, `formating.py`, `base_mapper.py`: the deferred-image branches (inactive with `img_decoder="cpu"`);
  `vectorize.py`, `rasterize.py`: `supports_deferred_images = True` (they touch no image).
- `prepare_pred_tracks.py`: tracks keyed `(label, id)` instead of `label * 100 + id` (collides beyond 100 tracks of a
  class in a scene).
- `PV_Map` (`rasterize.py`): `img_filenames` is optional (it is only passed to a commented-out visualisation).

## What was tested

On copies of a small KITScenes test set (5 scenes: 3 train, 2 val; extracted and as release zips) with
kitscenes-map-converter infos (converter format 3, 2 Hz, 114 train / 64 val samples) and a development version of the
kitscenes API (on `PYTHONPATH`), in the image of `docker/kitscenes/Dockerfile`:

- `tools/kitscenes/check_pipeline.py` (stage 2 config, the superset of the image transforms; CPU): datasets and
  tracks from the infos (cameras in `kitscenes.CAMERA_RING_NAMES` order, scenes consecutive and in time order,
  `prev = -1` exactly at the scene starts, one sequence group per val scene, history frames in the scene), GT and
  track counts (train 132 / 915 / 439 crossings / dividers / boundaries in 6 / 48 / 22 tracks, val 62 / 458 / 192
  in 4 / 25 / 7); `img_decoder='cpu'` against deferred decoding replayed on the CPU (OpenCV and DALI's CPU decoder)
  with the same draws, 5 frames per training sample: mean |diff| <= 2e-4, max 0.02 grey levels, camera matrices,
  metas, GT, masks and track IDs identical; `'cpu'` identical to MapTracker's file loader; extracted root and zips
  identical (images and JPEG bytes, CRC checked); the val GT equal to the converter's eval JSON (64 samples, 712
  elements, max 5e-5 m); an unreplayable transform and empty training samples refused at start-up. 101 checks, all
  passed.
- `python -m kitscenes_mmdet3d.check --decoders dali` (a development version of kitscenes-mmdet3d) on an RTX 6000 Ada (extracted and zips): mean 0.149,
  max 3.9 grey levels to OpenCV, 65 ms per batch of 12 images, no memory growth, peak 0.64 GB reserved.
- GPU smoke trainings with `img_decoder='dali'` at the configs' 480 x 736, batch 1, 8 iterations each, stage 2 from
  stage 1's and stage 3 from stage 2's checkpoint: losses finite; torch peak 10.9 GB (stage 1), 1.8 GB (stage 2),
  8.4 GB (stage 3; 8.5 GB with the vector memory active from the first iteration). The `'cpu'` fallback through
  `--cfg-options` ran too (4 iterations, stage 1).
- `tools/test.py --eval` with these checkpoints on 12 val samples (DALI in testing): stage 1 (BEV segmentation,
  mIoU) and stage 3 (vector mAP, `pos_predictions.pkl`), then `calculate_cmap.py` on it; numbers are meaningless after
  8 iterations, the evaluation ran through and wrote no GT cache.
- `tools/kitscenes/check_eval.py` (CPU, 64 val samples): the GT as predictions gives mAP = 1 and C-mAP = 1 with the
  GT track IDs; two divider IDs swapped in one frame give C-mAP 0.998 (dividers only); the GT tracked with
  MapTracker's IoU-based `prepare_pred_tracks.py` gives C-mAP 0.960 against the ID-based GT tracks.

Not tested: a full training, multi-GPU (DDP) runs, `img_decoder='gpu'`, the infos of the full release.

### Evaluation and test-mode checks

CPU only (`-e NVIDIA_VISIBLE_DEVICES=void`), in the image of `docker/kitscenes/Dockerfile`, first with development
versions of the KITScenes packages, then again with the released ones (kitscenes API 0.2.0, kitscenes-mmdet3d 0.2.0
installed, infos of kitscenes-map-converter 0.2.0, kitscenes-map-eval 0.2.0), for both label recipes, with a
re-conversion with `--no-imu` (another `labels_id`) next to them:

- `check_pipeline.py` (101 checks) and `check_eval.py` (mAP 1, C-mAP 1 / 0.998 swapped / 0.960 IoU tracks) pass.
- GT as predictions through `format_results` and `VectorEvaluate`: AP 1 for every class; the same submission in
  kitscenes-map-eval (2D, `kitscenes-map-eval --gt ... --dims 2`): mAP 1; the tracks submission with the stream infos'
  track IDs: C-mAP 1 (`--consistency`); kitscenes-map-eval refuses the submission against the re-conversion's GT.
  With `label_recipe = 'paper-v2.0.0'` the stream infos hold exactly the recipe's scored frames and score 1 too.
- A GT cache is reused for the same `labels_id` and collected again for the re-conversion's; a scored frame without a
  prediction, a submission of other `frames_id` / `labels_id`, infos without `eval_tokens`, infos of another label
  recipe, evaluating or training on label-free infos, a wrong `num_samples`, and (kitscenes-mmdet3d's `check_infos`)
  cameras out of order or a missing class are refused; predictions of unscored frames are ignored.
- Schedule: the config reads the number of train samples from the infos; a training dataset of another size is
  refused.
- Test mode: `tools/test.py --format-only` on the label-free test infos (an untrained checkpoint) writes
  `submission_kitscenes.json` and `..._tracks.json`; `kitscenes-map-eval --pred` accepts them. `source()` names the
  installed kitscenes-mmdet3d.
- The evaluation deadlock (above): `VectorEvaluate` after multi-threaded torch work in the parent hung > 240 s with
  multi-threaded pool workers, 3.5 s with single-threaded ones.

Not run with the released packages: the DALI decoders on a GPU, an image build from this Dockerfile.
