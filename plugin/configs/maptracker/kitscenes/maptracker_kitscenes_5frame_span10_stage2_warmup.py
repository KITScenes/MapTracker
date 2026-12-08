# KITScenes, 60 x 30 m, stage2_warmup: the AV2 newsplit config with the KITScenes data (docs/kitscenes.md).
# Differences: 6 ring cameras of 3504 x 2272 resized to 480 x 736 (about AV2's 608 x 608 pixels per camera, aspect
# kept), images read through the kitscenes API, resize before the photometric distortion, the converter's GT tracks
# (ID-based), interval 1 (the infos hold every 4th frame already), schedule from the train infos.
_base_ = ['../av2_newsplit/maptracker_av2_newsplit_5frame_span10_stage2_warmup.py']

custom_imports = dict(imports=['plugin.datasets.kitscenes_dataset'], allow_failed_imports=False)

data_root = '/data/kitscenes'  # KITScenes release root, extracted or zips
# Labels: label_recipe selects the converter output of that recipe (kitscenes-map-converter --labels): OUT is
# labels_out for "default", labels_out + "_paper-v2.0.0" for "paper-v2.0.0" (docs/kitscenes.md, "Reproducing the
# paper"); the datasets refuse infos of another recipe. An explicit ann_root overrides the folder.
label_recipe = 'default'
labels_out = './datasets/kitscenes'
# kitscenes-map-converter output: train, val (drop-empty) and the label-free test infos
ann_root = labels_out + ('' if label_recipe == 'default' else '_' + label_recipe) + '/streammapnet/'
# Camera JPEGs: 'dali' decodes on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes and
# record resize / photometric distortion / normalize / pad, replayed after decoding at the start of the model's
# forward); 'cpu' is the fallback: decode in the dataloader workers with OpenCV (bit for bit MapTracker's file
# loader, the code default). 'gpu' (nvJPEG through kitscenes.decode) leaks GPU memory on this cu113 stack.
img_decoder = 'dali'
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
img_size = (480, 736)  # H, W
num_cams = 6

num_gpus = 8
batch_size = 6  # as the AV2 config of this stage (model batch sizes are taken from there)


def _num_samples(path):
    """metadata.num_samples of an info file, else len(samples); None if it does not exist (kitscenes_benchmark)."""
    import os
    import pickle
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        infos = pickle.load(f)
    return infos.get('metadata', {}).get('num_samples') or len(infos['samples'])


# Schedule: MapTracker's AV2 epochs of this stage (3; 12 / 3 / 20 over the three stages), evaluations and
# checkpoints every num_epochs_interval epochs as on AV2; the iterations follow the train infos, read here (training
# refuses to start if data.train is another file or the infos are missing: kitscenes_benchmark.check_schedule)
train_infos = ann_root + 'kitscenes_stream_infos_train.pkl'
num_train_samples = _num_samples(train_infos)
num_iters_per_epoch = (num_train_samples or 0) // (num_gpus * batch_size)
num_epochs = 3
num_epochs_interval = num_epochs
total_iters = num_epochs * num_iters_per_epoch
eval_interval = num_epochs_interval * num_iters_per_epoch

cat2id = {'ped_crossing': 0, 'divider': 1, 'boundary': 2}
roi_size = (60, 30)
coords_dim = 2
num_points = 20
permute = True
canvas_size = (200, 100)
thickness = 3
bev_embed_dims = 256
num_feat_levels = 3
meta = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=False,
            output_format='vector')
meta_keys = ('token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation', 'img_shape',
             'scene_name')

model = dict(
    backbone_cfg=dict(
        transformer=dict(
            num_cams=num_cams,
            encoder=dict(
                transformerlayers=dict(
                    attn_cfgs=[
                        dict(type='TemporalSelfAttention', embed_dims=bev_embed_dims, num_levels=1),
                        dict(
                            type='SpatialCrossAttention',
                            deformable_attention=dict(type='MSDeformableAttention3D', embed_dims=bev_embed_dims,
                                                      num_points=8, num_levels=num_feat_levels),
                            embed_dims=bev_embed_dims,
                            num_cams=num_cams),
                    ])))),
)

vectorize = dict(type='VectorizeMap', coords_dim=coords_dim, roi_size=roi_size, sample_num=num_points, normalize=True,
                 permute=permute)
rasterize = dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size,
                 thickness=thickness, semantic_mask=True)
load_images = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder, read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
]
finish_images = [
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
]

train_pipeline = [vectorize, rasterize] + load_images + [dict(type='PhotoMetricDistortionMultiViewImage')] + \
    finish_images + [
        dict(type='PV_Map', img_shape=img_size, feat_down_sample=8, thickness=1, coords_dim=coords_dim, pv_mask=True,
             num_cams=num_cams, num_coords=3),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['img', 'vectors', 'semantic_mask', 'pv_mask'], meta_keys=meta_keys)]

test_pipeline = load_images + finish_images + [
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img'], meta_keys=meta_keys)]

kitscenes = dict(type='KITScenesDataset', label_recipe=label_recipe, data_root=data_root, meta=meta, roi_size=roi_size, cat2id=cat2id, interval=1)
val_infos = ann_root + 'kitscenes_stream_infos_val.pkl'
eval_config = dict(
    kitscenes, ann_file=val_infos,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=True, normalize=False, roi_size=roi_size),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors'], meta_keys=meta_keys)])
match_config = dict(
    kitscenes, ann_file=val_infos,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=False, normalize=True, roi_size=roi_size,
             sample_num=num_points),
        dict(type='RasterizeMap', roi_size=roi_size, coords_dim=coords_dim, canvas_size=canvas_size,
             thickness=thickness),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors', 'semantic_mask'], meta_keys=meta_keys)])

data = dict(
    train=dict(kitscenes, ann_file=train_infos, pipeline=train_pipeline),
    val=dict(kitscenes, ann_file=val_infos, pipeline=test_pipeline, eval_config=eval_config),
    test=dict(kitscenes, ann_file=val_infos, pipeline=test_pipeline, eval_config=eval_config),
)

evaluation = dict(interval=eval_interval)
checkpoint_config = dict(interval=eval_interval)
runner = dict(max_iters=total_iters)

load_from = 'work_dirs/maptracker_kitscenes_5frame_span10_stage1_bev_pretrain/latest.pth'
