#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Joint Stage-2 calibration on cached pre-norm windows and frozen teacher logits.

--input reads a weights-only torch.save dictionary: base_weight [H,H] (dense),
lm_head [V,H], tap_config (GlobalKVTapConfig fields), rank, alpha and batches.
Each float scale maps to a batch of x [B,D,H], block_positions [B,D], donor_k,
steering_delta [B,D,H], teacher_logits [B,D,V] and optional bridge KV arguments.
Use validation for held-out batches with the same schema. Optional lora_A,
lora_B and tap_state (unprefixed state_dict) resume existing Stage-1 weights.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernels.hyperflare_recipes.recipes.deepseek41.solodspark_tap_runtime import (
    resolve_global_kv_tap_runner,
)
from training import fp4_fp8_frozen_autograd as fp8
from training.global_kv_tap_reference import GlobalKVTapBridge, GlobalKVTapConfig


@dataclass(frozen=True)
class SteeredCalibrationConfig:
    steering_scales: tuple[float, ...] = (0.0, 1.0)
    unsteered_weight: float = 0.5
    steered_weight: float = 0.5
    parity_kl_weight: float = 0.1
    sink_reg_weight: float = 0.05
    sink_target_low: float = 0.15
    sink_target_high: float = 0.85
    use_fp8_ste_qat: bool = True
    lr: float = 5e-4
    tap_lr_mult: float = 3.0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    steps: int = 50
    temperature: float = 1.0
    seed: int = 20261220
    output_dir: str = ""

    def __post_init__(self):
        scales = self.steering_scales
        if len(set(scales)) != len(scales) or not all(map(math.isfinite, scales)):
            raise ValueError("steering scales must be finite and unique")
        if 0.0 not in scales or len(scales) < 2:
            raise ValueError("joint calibration needs zero and at least one nonzero scale")
        if not 0 <= self.sink_target_low <= self.sink_target_high <= 1:
            raise ValueError("invalid sink probability interval")
        if min(self.lr, self.tap_lr_mult, self.max_grad_norm, self.temperature, self.steps) <= 0:
            raise ValueError("learning rates, clipping, temperature and steps must be positive")
        if (
            min(self.unsteered_weight, self.steered_weight) <= 0
            or min(self.sink_reg_weight, self.parity_kl_weight, self.weight_decay) < 0
        ):
            raise ValueError("scale weights must be positive and penalties nonnegative")


def _effective_weight(layer: fp8.RowSelectiveLoRALinear) -> Tensor:
    return layer.base.dequantize() + layer.scaling * (layer.lora_B @ layer.lora_A)


class _MergedSTE(fp8.RowSelectiveLoRALinear):
    """Block-32 round-to-nearest forward, identity derivative through the merge."""

    def forward(self, x: Tensor) -> Tensor:
        weight = _effective_weight(self)
        with torch.no_grad():
            q, scale = fp8.quantize_fp8_e8m0(weight)
            rounded = fp8.dequant_fp8_e8m0(q, scale, out_dtype=torch.float32)
        return F.linear(x.float(), rounded + (weight - weight.detach())).to(x.dtype)


class SteeredDraftAdapterModel(nn.Module):
    """Train the MTP projection and reference tap. The fused serving snapshot is read-only."""

    def __init__(
        self,
        base_weight: Tensor,
        lm_head: Tensor,
        tap: GlobalKVTapBridge,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        use_fp8_ste_qat: bool = True,
    ):
        super().__init__()
        dim = tap.config.hidden_dim
        if base_weight.shape != (dim, dim) or lm_head.ndim != 2 or lm_head.size(1) != dim or rank < 1:
            raise ValueError("invalid projection, head or adapter geometry")
        base = fp8.FrozenQuantLinear(dim, dim, device=base_weight.device, use_native_kernels=False)
        base.load_float_weight(base_weight.detach())
        layer = (
            getattr(fp8, "FP8MergedLoRALinearSTE", _MergedSTE) if use_fp8_ste_qat else fp8.RowSelectiveLoRALinear
        )
        self.lora = layer(base, rank=rank, alpha=alpha)
        self.use_fp8_ste_qat = use_fp8_ste_qat
        self.global_kv_tap = tap
        self._runner = resolve_global_kv_tap_runner(tap)
        self.register_buffer("lm_head", lm_head.detach().float())

    @torch.no_grad()
    def merged_fp8(self) -> tuple[Tensor, Tensor]:
        return fp8.quantize_fp8_e8m0(_effective_weight(self.lora))

    def forward(
        self,
        x: Tensor,
        block_positions: Tensor,
        donor_k: Tensor,
        *,
        steering_scale=None,
        steering_delta=None,
        merged_weight=None,
        **kv,
    ) -> Tensor:
        hidden = self.lora(x) if merged_weight is None else F.linear(x.float(), merged_weight).to(x.dtype)
        delta = self._runner(
            hidden, block_positions, donor_k, steering_scale=steering_scale, steering_delta=steering_delta, **kv
        )
        return F.linear((hidden + delta).float(), self.lm_head)


Batch = dict[str, Tensor]


def _inputs(batch: Batch) -> Batch:
    return {key: value.detach() for key, value in batch.items() if key != "teacher_logits"}


class SteeredLocalSparkCalibrator:
    def __init__(self, model: SteeredDraftAdapterModel, config: SteeredCalibrationConfig):
        if config.use_fp8_ste_qat != model.use_fp8_ste_qat:
            raise ValueError("model and calibration QAT settings disagree")
        self.model = model
        self.config = config
        self.optimizer = torch.optim.AdamW(
            [
                {"name": "lora", "params": [model.lora.lora_A, model.lora.lora_B], "lr": config.lr},
                {
                    "name": "global_kv_tap",
                    "params": model.global_kv_tap.parameters(),
                    "lr": config.lr * config.tap_lr_mult,
                },
            ],
            weight_decay=config.weight_decay,
        )

    def _loss(self, logits, target, live):
        # For exact rejection sampling the probability of accepting at a given
        # depth is the overlap mass. A rejected or padded prefix cannot recover.
        log_q = F.log_softmax(logits / self.config.temperature, dim=-1)
        overlap = torch.minimum(log_q.exp(), target).sum(-1).clamp_max(1.0)
        survival = overlap.masked_fill(~live, 0.0).cumprod(-1).mean(0)
        kl = F.kl_div(log_q[live], target[live], reduction="batchmean")
        return kl + 1.0 - survival.mean(), survival, log_q

    def calibrate(self, batches: dict[float, Batch], *, validation: dict[float, Batch] | None = None) -> dict:
        cfg = self.config
        model = self.model
        validation = batches if validation is None else validation
        for dataset in (batches, validation):
            for scale in cfg.steering_scales:
                batch = dataset[scale]
                if batch["steering_delta"].shape != batch["x"].shape or not (batch["block_positions"] >= 0).any():
                    raise ValueError("each scale needs live positions and a matching steering delta")
        inputs = {s: _inputs(batches[s]) for s in cfg.steering_scales}
        targets = {
            s: (batches[s]["teacher_logits"].detach().float() / cfg.temperature).softmax(-1) for s in inputs
        }
        model.eval()
        with torch.no_grad():
            baseline = (model(**inputs[0.0]) / cfg.temperature).softmax(-1)
        before = self.evaluate(validation)
        model.train()
        norms = []
        for _ in range(cfg.steps):
            self.optimizer.zero_grad(set_to_none=True)
            for scale, args in inputs.items():
                live = args["block_positions"] >= 0
                logits = model(**args, steering_scale=scale)
                loss, _, log_q = self._loss(logits, targets[scale], live)
                if scale == 0:
                    loss = cfg.unsteered_weight * loss + cfg.parity_kl_weight * F.kl_div(
                        log_q[live], baseline[live], reduction="batchmean"
                    )
                else:
                    loss = cfg.steered_weight * loss / (len(inputs) - 1)
                loss.backward()
            sink = model.global_kv_tap.attn_sink.sigmoid()
            penalty = (sink - sink.clamp(cfg.sink_target_low, cfg.sink_target_high)).square().mean()
            (cfg.sink_reg_weight * penalty).backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            norms.append(float(model.global_kv_tap.o_up.weight.detach().norm()))
        model.eval()
        merged = model.merged_fp8()
        after = self.evaluate(validation, merged=merged)
        report = {
            "config": asdict(cfg),
            "tap_config": asdict(model.global_kv_tap.config),
            "rank": model.lora.rank,
            "alpha": model.lora.alpha,
            "before": before,
            "after": after,
            "tap_o_up_norm_by_step": norms,
        }
        if cfg.output_dir:
            self._export(Path(cfg.output_dir), report, merged)
        return report

    @torch.no_grad()
    def evaluate(self, batches: dict[float, Batch], *, merged=None) -> dict:
        model = self.model
        cfg = self.config
        if merged is None:
            merged = model.merged_fp8()
        weight = fp8.dequant_fp8_e8m0(*merged, out_dtype=torch.float32)
        tap = model.global_kv_tap
        result = {}
        for scale in cfg.steering_scales:
            batch = batches[scale]
            args = _inputs(batch)
            logits = model(**args, steering_scale=scale)
            deployed = model(**args, steering_scale=scale, merged_weight=weight)
            shock = float((deployed - logits).abs().max())
            if cfg.use_fp8_ste_qat and shock != 0:
                raise RuntimeError(f"merged FP8 logits changed at scale {scale}: {shock}")
            target = (batch["teacher_logits"].float() / cfg.temperature).softmax(-1)
            loss, survival, _ = self._loss(logits, target, batch["block_positions"] >= 0)
            depths = survival.tolist()
            metrics = {
                "expected_al": 1.0 + sum(depths),
                "survival_by_depth": depths,
                "mean_loss": float(loss),
                "tap_o_up_norm": float(tap.o_up.weight.norm()),
                "tap_attn_sink_sigmoid_mean": float(tap.attn_sink.sigmoid().mean()),
                "post_merge_fp8_max_abs_diff": shock,
            }
            if scale == 0:
                args.pop("steering_delta")
                untouched = model(**args)
                if not torch.equal(logits.view(torch.int32), untouched.view(torch.int32)):
                    raise RuntimeError("zero-scale steering changed draft logits")
                metrics["unsteered_zero_scale_max_abs_diff"] = float((logits - untouched).abs().max())
            result[str(float(scale))] = metrics
        return result

    def _export(self, directory: Path, report: dict, merged: tuple[Tensor, Tensor]):
        from safetensors.torch import save_file

        directory.mkdir(parents=True, exist_ok=True)
        q, scales = merged
        state = self.model.global_kv_tap.export_flat_state_dict()
        state.update(
            {
                "mtp.2.projection.lora_A": self.model.lora.lora_A.detach(),
                "mtp.2.projection.lora_B": self.model.lora.lora_B.detach(),
                "mtp.2.projection.weight": q,
                "mtp.2.projection.scale": scales.view(torch.uint8) if scales.element_size() == 1 else scales,
            }
        )
        manifest = json.dumps(report, indent=2, allow_nan=False)
        save_file(state, directory / "calibrated_adapter_and_tap.safetensors")
        (directory / "calibration_manifest.json").write_text(manifest + "\n", encoding="utf-8")


def synthetic_problem(config: SteeredCalibrationConfig):
    """Independent train and validation windows for a frozen low-rank, context-dependent teacher."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        dim, width, depth = 32, 8, 7
        tap = GlobalKVTapBridge(
            GlobalKVTapConfig(
                hidden_dim=dim, num_heads=2, q_rank=8, o_rank=8, head_dim=width, rope_head_dim=0, max_seq_len=64
            )
        )
        head = torch.randn(48, dim) / math.sqrt(dim)
        model = SteeredDraftAdapterModel(
            torch.randn(dim, dim) * 0.12, head, tap, use_fp8_ste_qat=config.use_fp8_ste_qat
        )
        base = model.lora.base.dequantize()
        correction = torch.randn(dim, 4) @ torch.randn(4, dim) * 0.012
        context = torch.randn(dim, width) * 0.08

        def windows(n):
            x = torch.randn(n, depth, dim)
            delta = torch.randn_like(x) * 0.5
            keys = torch.randn(n, 4, width)
            positions = torch.arange(depth).expand(n, -1) + 4
            result = {}
            for scale in config.steering_scales:
                features = x + scale * delta
                hidden = F.linear(features, base + correction)
                query = (hidden + scale * delta)[..., :width]
                attention = (query @ keys.transpose(1, 2) / math.sqrt(width)).softmax(-1)
                teacher = F.linear(hidden + F.linear(attention @ keys, context), head)
                result[scale] = {
                    "x": features,
                    "block_positions": positions,
                    "donor_k": keys,
                    "steering_delta": delta,
                    "teacher_logits": teacher,
                }
            return result

        return model, windows(24), windows(12)


def _load_problem(path: Path, config: SteeredCalibrationConfig):
    data = torch.load(path, map_location="cpu", weights_only=True)
    tap = GlobalKVTapBridge(GlobalKVTapConfig(**data["tap_config"]))
    if "tap_state" in data:
        tap.load_state_dict(data["tap_state"])
    model = SteeredDraftAdapterModel(
        data["base_weight"],
        data["lm_head"],
        tap,
        rank=data["rank"],
        alpha=data["alpha"],
        use_fp8_ste_qat=config.use_fp8_ste_qat,
    )
    if "lora_A" in data or "lora_B" in data:
        with torch.no_grad():
            for key in ("lora_A", "lora_B"):
                param = getattr(model.lora, key)
                if param.shape != data[key].shape:
                    raise ValueError(f"invalid {key} geometry")
                param.copy_(data[key])
    return model, data["batches"], data.get("validation")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-smoke", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--steering-scales", type=float, nargs="+", default=(0.0, 1.0))
    parser.add_argument("--use-fp8-ste-qat", action=argparse.BooleanOptionalAction, default=True)
    defaults = SteeredCalibrationConfig()
    for name in (
        "steps",
        "lr",
        "tap_lr_mult",
        "seed",
        "output_dir",
        "temperature",
        "weight_decay",
        "max_grad_norm",
        "unsteered_weight",
        "steered_weight",
        "parity_kl_weight",
        "sink_reg_weight",
        "sink_target_low",
        "sink_target_high",
    ):
        value = getattr(defaults, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    args.steering_scales = tuple(args.steering_scales)
    return args


def main(argv=None):
    args = parse_args(argv)
    config = SteeredCalibrationConfig(
        **{k: v for k, v in vars(args).items() if k not in ("synthetic_smoke", "input")}
    )
    if args.synthetic_smoke:
        problem = synthetic_problem(config)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            problem = _load_problem(args.input, config)
    model, batches, validation = problem
    report = SteeredLocalSparkCalibrator(model, config).calibrate(batches, validation=validation)
    print(json.dumps({key: report[key] for key in ("before", "after")}, indent=2, allow_nan=False))


if __name__ == "__main__":
    if "--synthetic-smoke" in sys.argv:
        torch.set_num_threads(1)
    main()
