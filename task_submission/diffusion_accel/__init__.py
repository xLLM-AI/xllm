"""Diffusion Acceleration reference implementation for MiniMax-H3 joint denoising.

This package mirrors the C++ strategy module integrated into xLLM v0.12.0
(``xllm/core/framework/diffusion_accel/``).  It is a self-contained reference
used for CPU/MPS self-tests and surrogate benchmarks; the production path lives
in the xLLM repository.
"""

from .config import AccelerationConfig, ConfigError
from .schedulers import MiniMaxH3FlowScheduler
from .spectral import dct_matrix, spectral_distance, spectral_probe
from .strategy import (
    AfterStepResult,
    DiffusionAccelError,
    DiffusionAccelerationStrategy,
    InvalidVelocityError,
    RequestContext,
    StepDecision,
    StepOrderError,
    StepVerification,
    StepVerificationError,
    StrategyStateError,
    tensor_bytes,
)

__all__ = [
    "AccelerationConfig",
    "ConfigError",
    "AfterStepResult",
    "DiffusionAccelError",
    "DiffusionAccelerationStrategy",
    "InvalidVelocityError",
    "MiniMaxH3FlowScheduler",
    "RequestContext",
    "StepDecision",
    "StepOrderError",
    "StepVerification",
    "StepVerificationError",
    "StrategyStateError",
    "dct_matrix",
    "spectral_distance",
    "spectral_probe",
    "tensor_bytes",
]
