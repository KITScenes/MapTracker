# MapTracker on KITScenes: training / evaluation environment.
#
# Upstream MapTracker uses Python 3.8, torch 1.9 (cu111), mmcv-full 1.6.0, mmdet 2.28.2, mmdet3d 1.0.0rc6. The
# kitscenes API (the images of the info files are read through it, see docs/kitscenes.md) needs Python >= 3.9, so
# this image has Python 3.9, torch 1.11.0+cu113, mmcv-full 1.7.0, mmdet 2.28.2, mmsegmentation 0.30.0, the upstream
# mmdetection3d v1.0.0rc6 (pure Python: its CUDA ops come prebuilt with mmcv-full), numpy 1.23.5 (np.int / np.float aliases still present), shapely 1.8,
# NVIDIA DALI 1.50 (img_decoder="dali", the KITScenes configs' setting: camera JPEGs decoded on the GPU) and the
# KITScenes packages from their release tags: the API with its map extra (kitscenes[map] @ v0.2.0) and
# kitscenes-mmdet3d (v0.2.0), from KITSCENES_API_GIT (github.com/KIT-MRT/kitscenes) and KITSCENES_GIT (github.com/KITScenes):
#   docker build -f docker/kitscenes/Dockerfile -t maptracker:kitscenes .
# Another tag or branch: --build-arg KITSCENES_API_REF=... / KITSCENES_MMDET3D_REF=...; a wheel or source tree in the
# build context (copied to /workspace/maptracker with the repository): KITSCENES_API_REQ / KITSCENES_MMDET3D_REQ, e.g.
#   --build-arg KITSCENES_MMDET3D_REQ=/workspace/maptracker/kitscenes_mmdet3d-0.2.0-py3-none-any.whl
# The build context is the repository root.
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ARG CMD="/bin/bash"
# GPU architectures the CUDA ops are compiled for (no GPU is visible during the build)
ARG TORCH_CUDA_ARCH_LIST="6.1;7.0;7.5;8.0;8.6+PTX"
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive
# python3.9-tk: upstream plugin/models/transformer_utils/fp16_dattn.py imports turtle (tkinter)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.9 python3.9-dev python3.9-venv python3.9-tk \
        git wget ca-certificates build-essential ninja-build \
        libglvnd-dev libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Python 3.9 virtual environment as the default python / pip
RUN python3.9 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV FORCE_CUDA=1
ENV MAX_JOBS=${MAX_JOBS}
RUN pip install --upgrade "pip<24.1" "setuptools<70" wheel

RUN pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
# numpy pinned first so nothing below pulls numpy 2
RUN pip install numpy==1.23.5
# old yapf: newer versions crash mmcv's config dump
RUN pip install yapf==0.40.1
RUN pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
RUN pip install mmdet==2.28.2 mmsegmentation==0.30.0

# upstream mmdetection3d v1.0.0rc6, as MapTracker's installation guide
RUN git clone --depth 1 --branch v1.0.0rc6 https://github.com/open-mmlab/mmdetection3d.git /workspace/mmdetection3d
WORKDIR /workspace/mmdetection3d
RUN pip install --no-build-isolation -v -e .

# MapTracker's requirements.txt with the pins that work on Python 3.9 / numpy 1.23: numba 0.56.4 (0.53 needs
# numpy < 1.21), networkx 2.5.1 (mmdet3d's networkx 2.2 does not import on Python 3.9), nuscenes-devkit 1.1.11
# (works with shapely 1.8), av2 0.2.1 (the AV2 dataset class is imported with the plugin); then numpy, shapely and
# OpenCV once more (mmcv-full pulls opencv-python 5 / numpy 2, av2 and nuscenes-devkit shapely 2)
RUN pip install numpy==1.23.5 "shapely==1.8.5.post1" numba==0.56.4 networkx==2.5.1 einops==0.6.1 \
        nuscenes-devkit==1.1.11 av2==0.2.1 imageio-ffmpeg==0.4.9 prettytable pyquaternion "ipython<8.13" \
        tensorboard
RUN pip install numpy==1.23.5 "shapely==1.8.5.post1" opencv-python==4.11.0.86 opencv-python-headless==4.11.0.86

# NVIDIA DALI for img_decoder="dali" (the CUDA 11 build brings its own nvJPEG, independent of torch's CUDA 11.3)
RUN pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110==1.50.0

# ImageNet weights of the image backbone (open-mmlab://detectron2/resnet50_caffe), so that trainings need no network
ENV TORCH_HOME=/opt/torch_home
RUN python -c "from mmcv.runner import CheckpointLoader; CheckpointLoader.load_checkpoint('open-mmlab://detectron2/resnet50_caffe', map_location='cpu')" \
    && chmod -R a+rX /opt/torch_home

# the repository (code; data, info files and work dirs are mounted)
COPY . /workspace/maptracker
WORKDIR /workspace/maptracker

# KITScenes API (training reads the images through it; kitscenes[map] brings lanelet2, unused by the training)
# and kitscenes-mmdet3d (the loaders, deferred decoding), from their tags; then numpy and shapely once more
ARG KITSCENES_GIT=https://github.com/KITScenes
ARG KITSCENES_API_GIT=https://github.com/KIT-MRT/kitscenes.git
ARG KITSCENES_API_REF=v0.2.0
ARG KITSCENES_MMDET3D_REF=v0.2.0
ARG KITSCENES_API_REQ="kitscenes[map] @ git+${KITSCENES_API_GIT}@${KITSCENES_API_REF}"
ARG KITSCENES_MMDET3D_REQ="kitscenes-mmdet3d @ git+${KITSCENES_GIT}/kitscenes-mmdet3d.git@${KITSCENES_MMDET3D_REF}"
RUN pip install "${KITSCENES_API_REQ}" "${KITSCENES_MMDET3D_REQ}" && pip install numpy==1.23.5 "shapely==1.8.5.post1"

# check the stack once at build time (and which kitscenes-mmdet3d the plugin imports)
RUN python -c "import numpy, shapely, torch, mmcv, mmdet, mmseg, mmdet3d, kitscenes, kitscenes_mmdet3d, nvidia.dali; \
assert numpy.__version__ == '1.23.5' and shapely.__version__.startswith('1.8'); \
print('stack:', torch.__version__, mmcv.__version__, mmdet.__version__, mmdet3d.__version__, numpy.__version__, \
kitscenes.__version__, nvidia.dali.__version__)" \
    && python -c "import plugin; from plugin.datasets.kitscenes_loading import source; print(source())"

# writable defaults for containers started as an unprivileged user (--user)
ENV HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib PYTHONPATH=/workspace/maptracker
ENV CMD="${CMD}"
CMD ${CMD}
