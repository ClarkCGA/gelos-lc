# single gelos pin shared by every stage — re-declared bare inside each stage
# that uses it. v0.12.0 adds the OlmoEarth v1.3 Base backbone (gelos#100:
# `olmoearth_v1_3_base[_s1s2]`, consumed by exp042-exp045) and the OlmoEarth
# v1.3 precomputed-embeddings backend (gelos#101: `cloud_embedding.backend:
# olmoearth`, consumed by exp046; needs the `olmoearth-embeddings` extra).
# v0.10-v0.11 brought OlmoEarth band subsets and the v1 factory deprecation
# (gelos#81), the optional `figure_format` (gelos#95) and figures that analysis
# always recreates (gelos#97). v0.9.0 adds the kNN geographic-distance metric and plots
# (gelos#85: `knn_geo_distance`, `knn_gsd_plot`, `knn_lat_diff_plot`); v0.8.0 is required for the Prithvi TL wrapper
# (gelos#78 / PR #90: `prithvi_eo_v2_*_tl_coords`, consumed by exp038/exp039
# via GELOSLCTimeLocationDataSet) and also brings per-config figure folders
# (gelos#89 / PR #91: figures land in `figures/{data_version}/{config_stem}/`
# and `figures/comparisons/{config_stem}/`). On top of v0.7.0's DINOv3 backbones
# and GELOSDataSet `clip_range_bands` (gelos#16/#88, forwarded unconditionally
# by GELOSLCDataSet) and v0.6.0's dataset timestamp/location hooks (gelos#79,
# used by GELOSLCMetadataDataSet) and OlmoEarth patch nodata masking (gelos#86).
# Keep in sync with the gelos pin in pyproject.toml's
# [tool.pixi.pypi-dependencies].
ARG GELOS_VERSION=v0.13.0

# OlmoEarth v1.3 (allenai/OlmoEarth-v1_3-Base) needs olmoearth_pretrain's
# AttentionPoolerConfig, which no PyPI release (<=0.1.2) ships yet, so every
# stage installs the upstream snapshot gelos pins — after gelos, and --no-deps
# so its torch>=2.9 pin does not replace the baked-in torch 2.7.1 (the
# inference path gelos uses runs on 2.7.1). Keep the SHA in sync with
# `_OLMOEARTH_PRETRAIN_V1_3_SNAPSHOT` in gelos/backbones/olmoearth_backbone.py
# and with [tool.pixi.pypi-dependencies.olmoearth-pretrain] in pyproject.toml.
ARG OLMOEARTH_PRETRAIN_SNAPSHOT="olmoearth-pretrain @ https://github.com/allenai/olmoearth_pretrain/archive/7353d1b5105a3ad662809a700c98065fc711f4ab.tar.gz"

# The base torch stays at 2.7.1 for terratorch 1.1.1 and the released
# olmoearth-pretrain 0.1.x that gelos depends on (torch>=2.7,<2.8), so pip
# installs don't replace the baked-in torch.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime AS base

ARG GELOS_VERSION
ARG OLMOEARTH_PRETRAIN_SNAPSHOT

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    make \
    curl \
    git \
    build-essential \
    libsqlite3-dev \
    zlib1g-dev \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/felt/tippecanoe.git /tmp/tippecanoe && \
    make -C /tmp/tippecanoe -j && \
    make -C /tmp/tippecanoe install && \
    rm -rf /tmp/tippecanoe

WORKDIR /app
ENV PYTHONPATH=/app

# --upgrade so a boto3 baked into the base image can't stay behind the exact
# botocore that awscli pins, which breaks boto3's import. brotli>=1.2: the
# huggingface_hub>=2 that terratorch/timm/olmoearth-pretrain resolve ships
# httpx2, whose Brotli decoder needs it; an older preinstalled brotli (the
# pytorch base image has 1.1.0) makes hf_hub_download of brotli-encoded files
# (e.g. OlmoEarth's config.json) fail with "TypeError: process() takes no
# keyword arguments". gelos pins this in its requirements.txt, which a
# `gelos @ git+...` install does not read.
RUN uv pip install --system --no-cache --upgrade awscli boto3 mkdocs ruff pytest "brotli>=1.2"
# pyarrow<26: terratorch 1.1.1 pins albumentations==1.4.10, which holds numpy
# below 2, and pyarrow 26 (Oct 2026) refuses to import on numpy 1.x ("pyarrow
# requires NumPy 2.0 or newer"). pyarrow does not declare numpy as a
# dependency, so the resolver cannot see the clash on its own. Keep in sync
# with pyproject.toml and docker/10-install-gelos.sh; lift once terratorch
# allows numpy 2.
RUN uv pip install --system --no-cache \
    "gelos[alphaearth,olmoearth-embeddings] @ git+https://github.com/ClarkCGA/gelos.git@${GELOS_VERSION}" \
    "pyarrow>=23,<26"
# After gelos on purpose: installed first, the gelos resolve could swap the
# snapshot for the PyPI 0.1.x release, which cannot build OlmoEarth v1.3.
RUN uv pip install --system --no-cache --no-deps "${OLMOEARTH_PRETRAIN_SNAPSHOT}"
RUN python -c "import torch, pyarrow, olmoearth_pretrain.nn.flexi_vit as fv; assert torch.__version__.startswith('2.7'), torch.__version__; assert hasattr(fv, 'AttentionPoolerConfig')"

COPY pyproject.toml README.md Makefile LICENSE /app/
COPY src/ /app/src/
RUN uv pip install --system --no-cache --no-deps -e . && \
    chmod -R a+w /app

FROM base AS test

COPY tests/ /app/tests/
# tests read the experiment and comparison configs (test_prithvi_tl.py,
# test_olmoearth_v1_3.py)
COPY configs/ /app/configs/
RUN chmod -R a+w /app/tests

CMD ["python", "-m", "pytest", "tests"]

FROM base AS prod

CMD ["make", "-h"]

FROM quay.io/jupyter/pytorch-notebook:cuda12-python-3.11 AS dev

ARG GELOS_VERSION
ARG OLMOEARTH_PRETRAIN_SNAPSHOT
# reused by the container-start hook (docker/10-install-gelos.sh)
ENV OLMOEARTH_PRETRAIN_SNAPSHOT=${OLMOEARTH_PRETRAIN_SNAPSHOT}

USER root

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    curl \
    make \
    git \
    build-essential \
    libsqlite3-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/felt/tippecanoe.git /tmp/tippecanoe && \
    make -C /tmp/tippecanoe -j && \
    make -C /tmp/tippecanoe install && \
    rm -rf /tmp/tippecanoe

WORKDIR /app

# --upgrade so a boto3 baked into the base image can't stay behind the exact
# botocore that awscli pins, which breaks boto3's import. brotli>=1.2: the
# huggingface_hub>=2 that terratorch/timm/olmoearth-pretrain resolve ships
# httpx2, whose Brotli decoder needs it; an older preinstalled brotli (the
# pytorch base image has 1.1.0) makes hf_hub_download of brotli-encoded files
# (e.g. OlmoEarth's config.json) fail with "TypeError: process() takes no
# keyword arguments". gelos pins this in its requirements.txt, which a
# `gelos @ git+...` install does not read.
RUN uv pip install --system --no-cache --upgrade awscli boto3 mkdocs ruff pytest "brotli>=1.2"

# The jupyter base ships torch 2.5/cu121, but the released olmoearth-pretrain
# that gelos depends on requires torch>=2.7,<2.8. Bake the matched torch/torchvision
# pair first so the gelos installs (here and at container start) resolve
# against it without touching torch.
RUN uv pip install --system --no-cache torch==2.7.1 torchvision==0.22.1
# pyarrow<26: terratorch 1.1.1 pins albumentations==1.4.10, which holds numpy
# below 2, and pyarrow 26 (Oct 2026) refuses to import on numpy 1.x ("pyarrow
# requires NumPy 2.0 or newer"). pyarrow does not declare numpy as a
# dependency, so the resolver cannot see the clash on its own. Keep in sync
# with pyproject.toml and docker/10-install-gelos.sh; lift once terratorch
# allows numpy 2.
RUN uv pip install --system --no-cache \
    "gelos[alphaearth,olmoearth-embeddings] @ git+https://github.com/ClarkCGA/gelos.git@${GELOS_VERSION}" \
    "pyarrow>=23,<26"
# After gelos on purpose: installed first, the gelos resolve could swap the
# snapshot for the PyPI 0.1.x release, which cannot build OlmoEarth v1.3.
RUN uv pip install --system --no-cache --no-deps "${OLMOEARTH_PRETRAIN_SNAPSHOT}"
RUN python -c "import torch, pyarrow, olmoearth_pretrain.nn.flexi_vit as fv; assert torch.__version__.startswith('2.7'), torch.__version__; assert hasattr(fv, 'AttentionPoolerConfig')"

COPY pyproject.toml README.md Makefile LICENSE /app/
COPY src/ /app/src/
RUN uv pip install --system --no-cache --no-deps -e .

CMD ["start-notebook.py"]
