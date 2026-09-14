"""Pure batch allocation and persona preparation shared by all adapters."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..models.persona import Persona
from ..persona_factory import generate_personas
from ..sampling import allocate, load_sampling, select_noise_cases


def stable_seed(run_id: str) -> int:
    """Return a reproducible 32-bit seed independent of PYTHONHASHSEED."""
    digest = hashlib.sha256(run_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


@dataclass(frozen=True)
class PreparedBatchPlan:
    mode: Literal["uniform", "weighted", "dimensions", "coverage-ucb"]
    names: list[str]
    pairs: list[tuple[str, int]]
    generated_personas: list[Persona] = field(default_factory=list)
    noise_overlay_for_idx: dict[int, list[Any]] = field(default_factory=dict)
    allocation: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def prepare_batch_plan(
    *, task_dir: str | Path, run_id: str, strategy: str,
    personas: str = "", trials: int = 1, total: int = 0,
    weights: dict[str, float] | None = None,
    dimensions: dict[str, dict[str, float]] | None = None,
) -> PreparedBatchPlan:
    """Prepare deterministic cases without performing model calls or I/O writes."""
    task_dir = Path(task_dir)
    weights = weights or {}
    dimensions = dimensions or {}
    seed = stable_seed(run_id)

    if dimensions:
        if total <= 0:
            raise ValueError("--dimensions 必须配合 --total N")
        generated = generate_personas(dimensions, task_dir, n=total, seed=seed)
        names = list(dict.fromkeys(persona.id for persona in generated))
        return PreparedBatchPlan(
            mode="dimensions", names=names,
            pairs=[(persona.id, index) for index, persona in enumerate(generated)],
            generated_personas=generated,
        )

    if total > 0:
        sampling_path = task_dir / "sampling.yaml"
        if not sampling_path.exists():
            raise ValueError(f"--total 模式需要 {sampling_path}")
        sampling = load_sampling(sampling_path)
        weights_use = dict(weights or sampling.weights)
        if personas:
            picked = {value.strip() for value in personas.split(",") if value.strip()}
            weights_use = {key: value for key, value in weights_use.items()
                           if key in picked}
        allocation = {
            key: count for key, count in allocate(weights_use, total).items()
            if count > 0
        }
        if strategy == "coverage-ucb":
            names = sorted(key for key, weight in weights_use.items() if weight > 0)
            return PreparedBatchPlan(
                mode="coverage-ucb", names=names,
                pairs=[("__budget__", index) for index in range(total)],
                allocation=allocation,
                warnings=(["coverage-ucb 暂不应用 sampling noise_overlay"]
                          if sampling.noise_overlay.rate > 0
                          and sampling.noise_overlay.kinds else []),
            )

        pairs = [(name, index) for name, count in allocation.items()
                 for index in range(count)]
        noise: dict[int, list[Any]] = {}
        overlay = sampling.noise_overlay
        if overlay.rate > 0 and overlay.kinds:
            for index in select_noise_cases(len(pairs), overlay.rate, seed):
                noise[index] = list(overlay.kinds)
        return PreparedBatchPlan(
            mode="weighted", names=list(allocation), pairs=pairs,
            noise_overlay_for_idx=noise, allocation=allocation,
        )

    names = ([value.strip() for value in personas.split(",") if value.strip()]
             if personas else
             sorted(path.stem for path in (task_dir / "personas").glob("*.yaml")))
    return PreparedBatchPlan(
        mode="uniform", names=names,
        pairs=[(name, index) for name in names for index in range(trials)],
    )
