"""Pure stopping policy used by adaptive batch execution."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CoverageStopPolicy:
    """Stop on declared target attainment or observed-evidence stagnation."""

    target: float = 1.0
    patience: int = 0
    no_observed_gain_waves: int = 0

    def observe(self, declared_coverage: float,
                observed_wave_gain: float) -> str | None:
        self.no_observed_gain_waves = (
            self.no_observed_gain_waves + 1 if observed_wave_gain == 0 else 0)
        if declared_coverage >= self.target:
            return "declared_coverage_target"
        if (self.patience
                and self.no_observed_gain_waves >= self.patience):
            return "observed_coverage_patience"
        return None
