"""Paper-protocol structural tests; no historical results are regenerated.

The frozen macrodata v1 config has *one* split predictor stage. Renaming the
stage to monolithic does not change executed mathematics and cannot be counted
as evidence for operator factorization. Any v2 multi-stage study needs its own
pre-outcome protocol and must not retrofit the closed v1 results.
"""
import copy

from fijepa.benchmark import ablation_signature, apply_ablation
from fijepa.config import load_config
from scripts.check_ablation_identifiability import effective_signature


IDENTIFYING_V1 = (
    "no_ema",
    "no_financial_regularizers",
    "no_uncertainty_heads",
    "no_memory",
)


def test_macro_full_enables_uncertainty_so_ablation_is_real():
    cfg = load_config("configs/benchmark_macro.yaml")
    assert cfg.model.stochastic is True
    assert effective_signature(apply_ablation(cfg, "no_uncertainty_heads")) != effective_signature(cfg)


def test_only_identifying_v1_conditions_change_executed_mechanisms():
    cfg = load_config("configs/benchmark_macro.yaml")
    full = effective_signature(cfg)
    for variant in IDENTIFYING_V1:
        assert effective_signature(apply_ablation(cfg, variant)) != full, variant


def test_operator_split_v1_changes_only_label_not_execution():
    cfg = load_config("configs/benchmark_macro.yaml")
    assert cfg.model.predictor_mode == "split"
    assert len(cfg.model.stage_names) == 1
    other = apply_ablation(cfg, "no_operator_split")
    # The old *configuration* signature correctly records different labels;
    # it is not a test that the numerical mechanism differs.
    assert ablation_signature(cfg, "no_operator_split") != ablation_signature(cfg, "full")
    assert effective_signature(other) == effective_signature(cfg)


def test_multi_stage_prospective_configuration_would_be_distinct():
    # Structural test only; does not authorize executing a new study.
    cfg = copy.deepcopy(load_config("configs/benchmark_macro.yaml"))
    cfg.model.stage_names = ["macro", "liquidity"]
    assert effective_signature(apply_ablation(cfg, "no_operator_split")) != effective_signature(cfg)


def test_renaming_single_stage_cannot_create_a_mechanism_ablation():
    cfg = load_config("configs/benchmark_macro.yaml")
    renamed = copy.deepcopy(cfg)
    renamed.model.stage_names = ["another_label"]
    assert effective_signature(renamed) == effective_signature(cfg)


def test_legacy_deterministic_alias_is_not_a_distinct_ablation():
    cfg = load_config("configs/benchmark_macro.yaml")
    assert ablation_signature(cfg, "deterministic") == ablation_signature(cfg, "no_uncertainty_heads")
    assert effective_signature(apply_ablation(cfg, "deterministic")) == effective_signature(
        apply_ablation(cfg, "no_uncertainty_heads")
    )


def test_macro_v1_operator_alias_preserves_outputs_and_gradients():
    """Guard the v1 interpretation against numerical use of a stage label."""
    import torch
    from fijepa.model import FIJEPA

    cfg = load_config("configs/benchmark_macro.yaml")
    alias = apply_ablation(cfg, "no_operator_split")

    def evaluate(config, x, seed):
        torch.random.default_generator.manual_seed(seed)
        model = FIJEPA(input_dim=x.shape[-1], config=config.model).eval()
        output = model(x)
        assert len(output["stages"]) == 1
        heads = ("return_head", "vol_head", "liq_head")
        sum(output[key].sum() for key in heads).backward()
        tensors = {k: v.detach() for k, v in output.items() if torch.is_tensor(v)}
        gradients = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        assert "latent" in tensors and gradients
        return tensors, gradients

    # Keep CPU RNG state local. No dataset, optimizer, or held-out observations.
    with torch.random.fork_rng(devices=[]):
        for seed in range(10):
            generator = torch.Generator().manual_seed(seed)
            x = torch.randn(8, cfg.data.context_length, 5, generator=generator)
            full = evaluate(cfg, x, seed + 77)
            control = evaluate(alias, x, seed + 77)
            for left, right in zip(full, control):
                assert left.keys() == right.keys()
                for key, value in left.items():
                    assert torch.isfinite(value).all(), (seed, key)
                    assert torch.equal(value, right[key]), (seed, key)
