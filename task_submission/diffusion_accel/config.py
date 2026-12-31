"""Configuration for the Diffusion Acceleration strategy module."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass


class ConfigError(ValueError):
    """Raised when an acceleration configuration is invalid."""


@dataclass(frozen=True)
class AccelerationConfig:
    """Request-scoped configuration.

    Required parameters from the task statement: ``enabled``, ``threshold`` and
    ``power``.  The remaining fields are internal safety knobs with fixed
    defaults; they are documented in the design document and keep the default
    behaviour against the specified 0.3 / 3.0 gate.
    """

    enabled: bool = False
    threshold: float = 0.3
    power: float = 3.0
    # Internal safety defaults (not expected to be tuned during acceptance).
    raic_gain: float = 1.0
    force_final_refresh: bool = True
    max_extrapolation_ratio: float = 4.0
    time_epsilon: float = 1e-6
    estimate_relative_bound: float = 8.0
    eps: float = 1e-6
    log_steps: bool = True

    def validate(self) -> "AccelerationConfig":
        if not isinstance(self.enabled, bool):
            raise ConfigError("enabled must be a boolean")
        for name in ("threshold", "power", "raic_gain", "max_extrapolation_ratio",
                     "time_epsilon", "estimate_relative_bound", "eps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ConfigError(f"{name} must be finite")
        if self.threshold <= 0.0:
            raise ConfigError("threshold must be > 0")
        if self.power <= 0.0:
            raise ConfigError("power must be > 0")
        if not (0.0 <= self.raic_gain <= 2.0):
            raise ConfigError("raic_gain must be in [0, 2]")
        if self.max_extrapolation_ratio < 1.0:
            raise ConfigError("max_extrapolation_ratio must be >= 1")
        if self.time_epsilon <= 0.0 or self.eps <= 0.0:
            raise ConfigError("time_epsilon and eps must be > 0")
        if self.estimate_relative_bound <= 1.0:
            raise ConfigError("estimate_relative_bound must be > 1")
        if not isinstance(self.force_final_refresh, bool):
            raise ConfigError("force_final_refresh must be a boolean")
        if not isinstance(self.log_steps, bool):
            raise ConfigError("log_steps must be a boolean")
        return self

    def fingerprint(self) -> str:
        """Stable digest used to check that every rank runs the same config."""

        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
