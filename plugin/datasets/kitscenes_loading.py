"""KITScenes glue: the one place MapTracker imports kitscenes-mmdet3d (the installed package, >= 0.2.0, < 0.3).

The info files of kitscenes-map-converter name each image by (scene id, frame index, camera); the loader
``LoadMultiViewImagesFromKITScenes`` (kitscenes-mmdet3d's mmcv-1.x transform) reads it through the kitscenes API
(extracted release or zips alike). With ``img_decoder="cpu"`` (the code default) it decodes in the dataloader workers
with OpenCV, bit for bit as MapTracker's file loader. With ``"dali"`` (set by the KITScenes configs) or ``"gpu"`` the
workers only read the JPEG bytes and the image transforms record their steps (resize, photometric distortion,
normalize, pad) on ``DeferredJpeg`` objects; :func:`decode_deferred_inputs` decodes and replays them on the model's
device at the start of ``BaseMapper.forward``, the history frames of multi-frame training included.

The same shape in the MapTracker, StreamMapNet and GlobalMapNet ports: the package, its framework module, the names
the port uses, the torch parts on first use (``decode_deferred_images``, ``has_deferred_images``) and :func:`source`.
"""

import os

import kitscenes_mmdet3d as ksm
from kitscenes_mmdet3d import (  # noqa: F401
    DeferredJpeg, DeferredJpegs, UnsupportedTransformError, draw_photometric, image_bytes, is_deferred,
    iter_transforms, record_normalize, record_pad, record_photometric, record_resize, sample_image_refs,
    sample_inputs)

FRAMEWORK = 'mmcv1'  # kitscenes_mmdet3d.mmcv1: the mmcv-1.x transforms
from kitscenes_mmdet3d.mmcv1 import LoadMultiViewImagesFromKITScenes  # noqa: E402,F401

_LAZY = ('decode_deferred_images', 'has_deferred_images')  # torch, imported on first use


def __getattr__(name):
    if name in _LAZY:
        return getattr(ksm, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def source():
    """Which kitscenes-mmdet3d the port runs on (for logs and the image's build check)."""
    return f'kitscenes_mmdet3d {ksm.__version__} from {os.path.dirname(ksm.__file__)}'


def has_deferred_inputs(kwargs):
    """Whether the forward inputs hold deferred JPEGs (``img`` or the images of ``all_prev_data``)."""
    if ksm.is_deferred(kwargs.get('img')):
        return True
    return any(ksm.is_deferred(prev.get('img')) for prev in (kwargs.get('all_prev_data') or []))


def decode_deferred_inputs(kwargs, device):
    """Decode the deferred JPEGs of a forward call on *device*, in place of *kwargs*: ``img`` (the current frame,
    ``(B, N, 3, H, W)``) and, in multi-frame training, ``all_prev_data[t]['img']`` of the history frames, all in one
    call (one DALI run per chunk of images). Returns *kwargs*.
    """
    prev = kwargs.get('all_prev_data') or []
    slots = [(kwargs, 'img')] if ksm.is_deferred(kwargs.get('img')) else []
    slots += [(p, 'img') for p in prev if ksm.is_deferred(p.get('img'))]
    if not slots:
        return kwargs
    decoded = ksm.decode_deferred_images([holder[key] for holder, key in slots], device)
    for (holder, key), img in zip(slots, decoded):
        holder[key] = img
    return kwargs
