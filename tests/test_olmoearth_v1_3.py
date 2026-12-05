"""CPU-only, offline tests for the OlmoEarth v1.3 experiments (issue #53).

No weight downloads and no network: the tests check the environment pin
(gelos >= v0.12.0 plus the olmoearth-pretrain snapshot), the structure of
exp042-exp046, that their data blocks produce the batches the backbone
expects, and that every comparison config points at experiments, strategies
and layers that exist. Running the real configs end to end is the job of
``scripts/smoke_configs.py``.
"""

import copy
from pathlib import Path

import pytest
from test_data import dummy_gelos_data  # noqa: F401 — pytest fixture
import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
COMPARISONS = CONFIGS / "comparisons"

S2_CONTROL = "exp042_olmoearth_v1_3_base_s2_timestamps"
S2_S1 = "exp043_olmoearth_v1_3_base_s2_s1_timestamps"
BLUE_PERTURB = "exp044_olmoearth_v1_3_base_s2_timestamps_blue_perturb"
NIR_PERTURB = "exp045_olmoearth_v1_3_base_s2_timestamps_nir_perturb"
PRECOMPUTED = "exp046_olmoearth_v1_3_embeddings_middle_patch"
ALPHAEARTH = "exp023_alphaearth_middle_patch"

MODEL_ID = "allenai/OlmoEarth-v1_3-Base"
V1_3_BACKBONES = ["olmoearth_v1_3_base", "olmoearth_v1_3_base_s1s2"]

# (config stem, registered model name, experiment_name, model.title)
V1_3_MODEL_CONFIGS = [
    (
        S2_CONTROL,
        "olmoearth_v1_3_base",
        "OlmoEarth V1.3 Base S2",
        "OlmoEarth V1.3 Base S2 + Timestamps",
    ),
    (
        S2_S1,
        "olmoearth_v1_3_base_s1s2",
        "OlmoEarth V1.3 Base S2+S1",
        "OlmoEarth V1.3 Base S2+S1 + Timestamps",
    ),
    (
        BLUE_PERTURB,
        "olmoearth_v1_3_base",
        "OlmoEarth V1.3 Base S2 - Blue Band Perturbation",
        "OlmoEarth V1.3 Base S2",
    ),
    (
        NIR_PERTURB,
        "olmoearth_v1_3_base",
        "OlmoEarth V1.3 Base S2 - NIR Band Perturbation",
        "OlmoEarth V1.3 Base S2",
    ),
]
V1_3_MODEL_STEMS = [row[0] for row in V1_3_MODEL_CONFIGS]

N_TIMESTEPS = 4
N_S2_BANDS = 12
N_S1_BANDS = 2


def _load(stem: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{stem}.yaml").read_text())


def _datamodule(cfg: dict, data_root: str):
    """Instantiate a config's data block the way gelos.generation does."""
    from gelos.generation import instantiate_recursive
    from gelos.normalization import inject_model_normalization

    cfg = copy.deepcopy(cfg)
    cfg["data"]["init_args"]["data_root"] = data_root
    model_name = cfg.get("model", {}).get("init_args", {}).get("model")
    if isinstance(model_name, str):
        inject_model_normalization(cfg["data"]["init_args"], model_name)
    datamodule = instantiate_recursive(cfg["data"])
    datamodule.setup("predict")
    return datamodule


# ---------------------------------------------------------------------------
# Pin guards: these fail on an env that is not on gelos v0.12.0 + the snapshot.
# ---------------------------------------------------------------------------


def test_v1_3_backbones_registered():
    """Pin guard: fails on gelos < v0.12.0, which has no OlmoEarth v1.3 factories."""
    import gelos.generation  # noqa: F401 — registers the OlmoEarth factories
    from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

    for name in V1_3_BACKBONES:
        assert name in TERRATORCH_BACKBONE_REGISTRY, f"{name} not registered"


def test_olmoearth_pretrain_can_build_v1_3():
    """Pin guard: the env must carry the olmoearth-pretrain snapshot on torch 2.7."""
    import olmoearth_pretrain.nn.flexi_vit as flexi_vit
    import torch

    hint = (
        "OlmoEarth v1.3 needs the olmoearth-pretrain upstream snapshot pinned in "
        "pyproject.toml ([tool.pixi.pypi-dependencies.olmoearth-pretrain]) and the "
        "Dockerfile (OLMOEARTH_PRETRAIN_SNAPSHOT); no PyPI release <= 0.1.2 can build it"
    )
    assert hasattr(flexi_vit, "AttentionPoolerConfig"), hint
    assert torch.__version__.startswith("2.7"), (
        f"torch {torch.__version__}: the snapshot's torch>=2.9 requirement must not replace "
        "the torch==2.7.* pin (see the dependency override in pyproject.toml)"
    )


def test_olmoearth_cloud_backend_registered():
    """Pin guard: fails on gelos < v0.12.0, which has no precomputed OlmoEarth backend."""
    from gelos.cloud_embeddings.runner import BACKENDS

    assert "olmoearth" in BACKENDS


# ---------------------------------------------------------------------------
# Model configs (exp042-exp045).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem, model_name, experiment_name, title", V1_3_MODEL_CONFIGS)
def test_v1_3_configs_select_the_v1_3_checkpoint(stem, model_name, experiment_name, title):
    cfg = _load(stem)
    init_args = cfg["model"]["init_args"]
    model_args = init_args["model_args"]

    assert cfg["experiment_name"] == experiment_name
    assert cfg["model"]["title"] == title
    assert init_args["model"] == model_name
    assert model_args["model_id"] == MODEL_ID
    assert cfg["data_version"] == "v0.50.1"
    assert (
        cfg["data"]["init_args"]["dataset_class"] == "src.gelosdataset_lc.GELOSLCMetadataDataSet"
    )
    # The backbone normalizes internally and consumes the time axis natively.
    assert cfg["data"]["init_args"]["normalize"] is False
    assert "db_scale_bands" not in cfg["data"]["init_args"]
    assert init_args["temporal_cfg"]["temporal_wrapper"] is False
    # Token layout the slices and the comparison configs rely on: (B, 4*36, 768).
    assert model_args["patch_size"] == 4
    assert model_args["spatial_pooling"] == 4
    assert model_args["temporal_pooling"] == "keep"
    assert init_args["layers"] == [-1]


@pytest.mark.parametrize("stem", V1_3_MODEL_STEMS)
def test_v1_3_bands_match_between_data_and_model(stem):
    cfg = _load(stem)
    data_bands = cfg["data"]["init_args"]["bands"]
    model_args = cfg["model"]["init_args"]["model_args"]

    assert data_bands["S2L2A"] == model_args["bands"]
    assert len(model_args["bands"]) == N_S2_BANDS
    if stem == S2_S1:
        assert data_bands["S1RTC"] == model_args["bands_s1"] == ["VV", "VH"]
    else:
        assert set(data_bands) == {"S2L2A"}
        assert "bands_s1" not in model_args


def test_s2_s1_config_differs_from_control_only_in_intended_keys():
    control = _load(S2_CONTROL)
    s2_s1 = _load(S2_S1)

    s2_s1["experiment_name"] = control["experiment_name"]
    s2_s1["model"]["title"] = control["model"]["title"]
    s2_s1["model"]["init_args"]["model"] = control["model"]["init_args"]["model"]
    del s2_s1["data"]["init_args"]["bands"]["S1RTC"]
    del s2_s1["model"]["init_args"]["model_args"]["bands_s1"]
    assert s2_s1 == control


@pytest.mark.parametrize(
    "stem, perturbed_band", [(BLUE_PERTURB, "BLUE"), (NIR_PERTURB, "NIR_NARROW")]
)
def test_perturbation_configs_differ_from_control_only_in_intended_keys(stem, perturbed_band):
    control = _load(S2_CONTROL)
    perturbed = _load(stem)

    assert perturbed["data"]["init_args"]["perturb_bands"] == {"S2L2A": {perturbed_band: 0.1}}

    # Perturbation runs only extract embeddings: same strategies and slices as
    # the control (so 06d pairs each chip with itself), no analysis steps.
    control_strategies = control["embedding_extraction_strategies"]
    perturbed_strategies = perturbed["embedding_extraction_strategies"]
    assert perturbed_strategies.keys() == control_strategies.keys()
    for key, strategy in perturbed_strategies.items():
        assert strategy == {
            "title": control_strategies[key]["title"],
            "slice_args": control_strategies[key]["slice_args"],
        }

    perturbed["experiment_name"] = control["experiment_name"]
    perturbed["model"]["title"] = control["model"]["title"]
    del perturbed["data"]["init_args"]["perturb_bands"]
    perturbed["embedding_extraction_strategies"] = control_strategies
    assert perturbed == control


@pytest.mark.parametrize("stem", V1_3_MODEL_STEMS)
def test_v1_3_data_block_instantiates(stem, dummy_gelos_data):  # noqa: F811
    datamodule = _datamodule(_load(stem), dummy_gelos_data)
    batch = next(iter(datamodule.predict_dataloader()))

    assert batch["timestamps"].shape == (1, N_TIMESTEPS, 3)
    image = batch["image"]
    if stem == S2_S1:
        assert image["S2L2A"].shape == (1, N_S2_BANDS, N_TIMESTEPS, 96, 96)
        assert image["S1RTC"].shape == (1, N_S1_BANDS, N_TIMESTEPS, 96, 96)
    else:
        assert image.shape == (1, N_S2_BANDS, N_TIMESTEPS, 96, 96)


# ---------------------------------------------------------------------------
# Precomputed config (exp046).
# ---------------------------------------------------------------------------


def test_precomputed_config_is_valid(tmp_path, dummy_gelos_data):  # noqa: F811
    from gelos.cloud_embeddings.aggregate import POOLS
    from gelos.cloud_embeddings.patches import resolve_patch_indices
    from gelos.cloud_embeddings.runner import BACKENDS

    cfg = _load(PRECOMPUTED)
    cloud = cfg["cloud_embedding"]

    # The two generation paths are mutually exclusive in gelos.generation.
    assert "model" not in cfg
    assert cfg["null_handling"] == "zero"

    assert cloud["backend"] in BACKENDS
    # The sharded store rejects chunk_cache_dir at construction.
    assert "chunk_cache_dir" not in cloud["init_args"]
    # No network at construction: zone readers are opened lazily on first fetch.
    backend = BACKENDS[cloud["backend"]](cache_dir=tmp_path, **cloud["init_args"])
    assert backend.dims == 128

    for name, spec in cloud["extraction_strategies"].items():
        assert spec.get("pool", "mean") in POOLS, name
    # Centre patch of the 6x6 grid = token 14 of the model configs.
    assert resolve_patch_indices(cloud["extraction_strategies"]["middle_patch"], 6, 6) == [(2, 2)]
    # Analysis reads each cloud strategy's output dir as a "layer".
    assert set(cfg["embedding_extraction_strategies"]) == set(cloud["extraction_strategies"])

    datamodule = _datamodule(cfg, dummy_gelos_data)
    assert len(datamodule.dataset) == 1


def test_precomputed_config_mirrors_alphaearth():
    """exp046 is exp023 with another backend: same patch, pooling and analysis."""
    alphaearth = _load(ALPHAEARTH)
    precomputed = _load(PRECOMPUTED)

    assert precomputed["cloud_embedding"]["init_args"] == {"dims": 128}
    title = "OlmoEarth V1.3 Precomputed (Center Patch)"
    assert precomputed["cloud_embedding"]["extraction_strategies"]["middle_patch"] == {
        "title": title,
        "patches": "center_1x1",
        "pool": "flatten",
    }
    assert precomputed["embedding_extraction_strategies"]["middle_patch"]["title"] == title

    # Neutralise the intended differences; everything else must be identical.
    cloud, alphaearth_cloud = precomputed["cloud_embedding"], alphaearth["cloud_embedding"]
    precomputed["experiment_name"] = alphaearth["experiment_name"]
    cloud["backend"] = alphaearth_cloud["backend"]
    cloud["init_args"] = alphaearth_cloud["init_args"]
    cloud["extraction_strategies"]["middle_patch"]["title"] = alphaearth_cloud[
        "extraction_strategies"
    ]["middle_patch"]["title"]
    precomputed["embedding_extraction_strategies"]["middle_patch"]["title"] = alphaearth[
        "embedding_extraction_strategies"
    ]["middle_patch"]["title"]
    assert precomputed == alphaearth


# ---------------------------------------------------------------------------
# Comparison configs: every reference must resolve.
# ---------------------------------------------------------------------------

COMPARISON_PATHS = sorted(COMPARISONS.glob("*.yaml"))


@pytest.mark.parametrize("path", COMPARISON_PATHS, ids=lambda p: p.stem)
def test_comparison_references_resolve(path):
    comparison = yaml.safe_load(path.read_text())
    assert comparison["experiments"], f"{path.name}: no experiments"

    for experiment in comparison["experiments"]:
        config_path = CONFIGS / f"{experiment['config']}.yaml"
        assert config_path.exists(), f"{path.name}: {experiment['config']} has no config file"
        cfg = yaml.safe_load(config_path.read_text())

        assert experiment["data_version"] == cfg["data_version"], experiment
        assert experiment["strategy"] in cfg["embedding_extraction_strategies"], experiment
        if "cloud_embedding" in cfg:
            assert experiment["layer"] in cfg["cloud_embedding"]["extraction_strategies"], (
                experiment
            )


def test_olmoearth_comparisons_use_v1_3():
    """v1.3 superseded v1.2: no comparison may reference a removed v1.2 experiment."""
    referenced = {}
    for path in COMPARISON_PATHS:
        comparison = yaml.safe_load(path.read_text())
        referenced[path.stem] = {experiment["config"] for experiment in comparison["experiments"]}

    for name, stems in referenced.items():
        stale = sorted(stem for stem in stems if "olmoearth_v1_2" in stem)
        assert not stale, f"{name} still references {stale}"

    with_precomputed = {name for name, stems in referenced.items() if PRECOMPUTED in stems}
    for prefix in ("01c_", "02_"):
        expected = {name for name in referenced if name.startswith(prefix)}
        assert expected, f"no comparison config starts with {prefix}"
        assert expected <= with_precomputed, (
            f"{PRECOMPUTED} missing from {expected - with_precomputed}"
        )

    band_ablation = referenced["06d_olmoearth_band_ablation_middle_patch"]
    assert band_ablation == {S2_CONTROL, BLUE_PERTURB, NIR_PERTURB}
