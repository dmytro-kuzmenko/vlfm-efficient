FROM mambaorg/micromamba:2.0.5 AS mamba
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    MAMBA_ROOT_PREFIX=/opt/mamba VLFM_ROOT=/opt/vlfm YOLOV7_ROOT=/opt/yolov7
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git ca-certificates curl tmux libegl1 libgl1 libglib2.0-0 libgomp1 libmagic1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=mamba /bin/micromamba /usr/local/bin/micromamba
RUN micromamba create -y -p /opt/habitat -c conda-forge -c aihabitat \
    python=3.9 pip 'numpy=1.26.4' 'habitat-sim=0.2.4=py3.9_headless_bullet*' \
    && micromamba clean --all --yes

ARG VLFM_REF=584ed56008754fde7997d904983607def8328322
ARG YOLO_REF=a207844b1ce82d204ab36d87d496728d3d2348e7
RUN git clone https://github.com/bdaiinstitute/vlfm.git "$VLFM_ROOT" \
    && git -C "$VLFM_ROOT" checkout "$VLFM_REF" \
    && git clone https://github.com/WongKinYiu/yolov7.git "$YOLOV7_ROOT" \
    && git -C "$YOLOV7_ROOT" checkout "$YOLO_REF"

# Isolate Habitat's legacy PyTorch from the CUDA 11.8 perception workers.
ENV PATH="/opt/habitat/bin:${PATH}"
WORKDIR /opt/vlfm
RUN python -m pip install 'pip<25' 'setuptools<81' wheel \
    && python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
       --extra-index-url https://download.pytorch.org/whl/cu113 \
    && python -m pip install numpy==1.26.4 opencv-python==4.5.5.64 open3d==0.18.0 \
       habitat-lab==0.2.420230405 habitat-baselines==0.2.420230405 \
       'moviepy<2' 'hydra-core==1.3.2' flask requests 'pillow<11' \
       git+https://github.com/naokiyokoyama/frontier_exploration.git@8523aa857e4b81d15e14a506fe94a77d5f2e7d5d \
       git+https://github.com/naokiyokoyama/depth_camera_filtering.git@39d6e2f391c8b2198a67ad96f94bf6da0acd48a0 \
    && python -m pip install --no-deps -e . \
    && python -m venv /opt/perception

WORKDIR /opt/vlfm-efficient
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
RUN python -m pip install . \
    && /opt/perception/bin/python -m pip install 'pip<25' 'setuptools<81' wheel \
    && /opt/perception/bin/python -m pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 \
       --extra-index-url https://download.pytorch.org/whl/cu118 \
    && /opt/perception/bin/python -m pip install '.[gpu,vqa]'
ENV PATH="/opt/perception/bin:${PATH}"
CMD ["python", "scripts/run_eval.py", "--mode", "smoke"]
