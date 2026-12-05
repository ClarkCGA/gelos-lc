#!/bin/bash
set -e

# The image bakes torch 2.7.1 / torchvision 0.22.1 plus the olmoearth-pretrain
# upstream snapshot that OlmoEarth v1.3 needs (see the Dockerfile). That
# snapshot declares torch>=2.9, so an unconstrained re-resolve of the local
# gelos checkout may upgrade torch or replace the snapshot with a PyPI release.
# Pin the torch pair for this resolve, then restore the snapshot if it was lost.
overrides="$(mktemp)"
printf 'torch==2.7.1\ntorchvision==0.22.1\n' > "${overrides}"
# pyarrow<26: numpy stays <2 (terratorch -> albumentations 1.4.10) and pyarrow
# 26 will not import on numpy 1.x — see the Dockerfile.
uv pip install --system --no-cache --override "${overrides}" \
    -e "/app/gelos[alphaearth,olmoearth-embeddings]" "pyarrow>=23,<26"
rm -f "${overrides}"

python -c "import olmoearth_pretrain.nn.flexi_vit as fv, sys; sys.exit(not hasattr(fv, 'AttentionPoolerConfig'))" \
    || uv pip install --system --no-cache --no-deps "${OLMOEARTH_PRETRAIN_SNAPSHOT}"
