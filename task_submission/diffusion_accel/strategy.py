"""Request-scoped Diffusion Acceleration strategy module (reference impl).

Interface (fixed phase order):
    initialize -> [before_step -> after_step -> scheduler_step
                   -> apply_correction -> verify_step] * num_steps
               -> reset

The module implements three coupled mechanisms:

* spectral gate: 3-D DCT-II fingerprint of the generated video suffix compared
  with the fingerprint stored at the last refresh anchor;
* SGVE: linear velocity extrapolation from the two most recent *true* refresh
  anchors (per modality, own solver time grid);
* RAIC: one-shot integral-error correction at the refresh that closes a reuse
  segment, computed from the freshly computed true velocity.

Only ``before_step`` may invoke the native DiT, and only on refresh.  All
estimated or corrected quantities stay outside the true history anchors.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import resource
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from .config import AccelerationConfig, ConfigError
from .spectral import spectral_distance, spectral_probe


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class DiffusionAccelError(RuntimeError):
    """Base error for the strategy module."""


class StrategyStateError(DiffusionAccelError):
    """Method called before initialize or after reset, or state is corrupted."""


class StepOrderError(DiffusionAccelError):
    """Steps are not presented monotonically."""


class StepVerificationError(DiffusionAccelError):
    """Scheduler / trajectory step numbers disagree at verify_step."""


class InvalidVelocityError(DiffusionAccelError):
    """Native DiT returned a non-finite or mis-shaped velocity."""


# --------------------------------------------------------------------------- #
# Public result records
# --------------------------------------------------------------------------- #
@dataclass
class RequestContext:
    request_id: str
    enabled: bool
    config: AccelerationConfig
    config_fingerprint: str
    num_steps: int
    condition_rows: Tuple[int, int]
    target_spatial_grid: Tuple[int, int, int]
    rank: int
    world_size: int


@dataclass
class StepDecision:
    step: int
    branch: str  # "refresh" | "reuse"
    reason: str
    video_velocity: Optional[torch.Tensor]
    audio_velocity: Optional[torch.Tensor]
    gate_score: Optional[float]
    threshold: float
    local_branch: str = ""
    local_reason: str = ""
    reused_before: int = 0


@dataclass
class AfterStepResult:
    video_velocity: torch.Tensor
    audio_velocity: torch.Tensor
    correction: Optional[Tuple[torch.Tensor, torch.Tensor]]
    raic_applied: bool
    segment_reuse_count: int


@dataclass
class StepVerification:
    step: int
    branch: str
    reason: str
    video_scheduler_steps: int
    audio_scheduler_steps: int
    video_cursor: int
    audio_cursor: int


# --------------------------------------------------------------------------- #
# Internal state
# --------------------------------------------------------------------------- #
@dataclass
class _Anchor:
    time: float
    state: torch.Tensor  # generated suffix state at refresh, FP32, detached
    velocity: torch.Tensor  # true velocity, generated suffix, FP32, detached


@dataclass
class _IntegralAccumulator:
    """Online accumulators for the RAIC integral error of one modality.

    For reuse steps j in the open segment (anchor at time t_prev):

        A = sum_j h_j * v_hat_j
        B = sum_j h_j
        S = sum_j h_j * (t_j - t_prev)

    With the refresh true velocity v_k at t_k, the error versus the linearly
    interpolated true velocity along the segment is

        err = A - B * v_prev - (S / (t_k - t_prev)) * (v_k - v_prev).
    """

    A: Optional[torch.Tensor] = None
    B: float = 0.0
    S: float = 0.0
    count: int = 0


@dataclass
class _RequestState:
    request_id: str
    enabled: bool
    num_steps: int
    cond_video: int
    cond_audio: int
    grid: Tuple[int, int, int]
    t_video: List[float]
    t_audio: List[float]
    anchors: Dict[str, Deque[_Anchor]]
    accum: Dict[str, _IntegralAccumulator]
    ref_spectrum: Optional[torch.Tensor]
    # step bookkeeping
    next_step: int = 0
    current_step: Optional[int] = None
    current_branch: Optional[str] = None
    current_reason: Optional[str] = None
    scheduler_steps: Dict[str, int] = field(default_factory=lambda: {"video": 0, "audio": 0})
    cursor: Dict[str, int] = field(default_factory=lambda: {"video": 0, "audio": 0})
    # per-step scratch (cleared in before_step)
    pending_decision: Optional[StepDecision] = None
    pending_probe: Optional[torch.Tensor] = None
    pending_estimate: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    pending_correction: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    pending_full_shapes: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
    pending_state_valid: bool = False
    pending_anchor_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    segment_closed: bool = False
    last_segment_reuse_count: int = 0
    last_raic_applied: bool = False
    last_raic_valid: bool = False
    last_raic_skip_reason: str = ""
    apply_done: bool = False
    stage: str = "idle"
    video_dtype: Any = torch.float32
    audio_dtype: Any = torch.float32
    # timing
    step_started_at: float = 0.0
    phase_ms: Dict[str, float] = field(default_factory=dict)
    # cumulative counters
    refresh_total: int = 0
    reuse_total: int = 0
    raic_total: int = 0


# --------------------------------------------------------------------------- #
# Tensor accounting helpers
# --------------------------------------------------------------------------- #
def tensor_bytes(obj: Any) -> int:
    """Sum unique tensor storage bytes reachable from ``obj``."""

    seen_objs: set[int] = set()
    seen_storages: set[Tuple[str, int]] = set()
    total = 0

    def visit(x: Any) -> None:
        nonlocal total
        if x is None or isinstance(x, (str, bytes, int, float, bool)):
            return
        oid = id(x)
        if oid in seen_objs:
            return
        seen_objs.add(oid)
        if isinstance(x, torch.Tensor):
            storage = x.untyped_storage()
            key = (str(x.device), storage.data_ptr())
            if key not in seen_storages:
                seen_storages.add(key)
                total += storage.nbytes()
            return
        if isinstance(x, dict):
            for v in x.values():
                visit(v)
            return
        if isinstance(x, (list, tuple, set, frozenset)):
            for v in x:
                visit(v)
            return
        if isinstance(x, deque):
            for v in x:
                visit(v)
            return
        if dataclasses.is_dataclass(x):
            for f in dataclasses.fields(x):
                visit(getattr(x, f.name))
            return
        if hasattr(x, "__dict__"):
            visit(vars(x))

    visit(obj)
    return total


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


_MPS_AVAILABLE: Optional[bool] = None


def _device_allocated_bytes() -> Optional[int]:
    global _MPS_AVAILABLE
    if _MPS_AVAILABLE is None:
        try:
            _MPS_AVAILABLE = bool(torch.backends.mps.is_available())
        except Exception:
            _MPS_AVAILABLE = False
    try:
        if _MPS_AVAILABLE:
            return int(torch.mps.current_allocated_memory())
        if torch.cuda.is_available():
            return int(torch.cuda.memory_allocated())
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            return int(npu.memory_allocated())
    except Exception:
        pass
    return None


def _device_peak_allocated_bytes() -> Optional[int]:
    try:
        if _MPS_AVAILABLE:
            return int(torch.mps.driver_allocated_memory())
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            return int(npu.max_memory_allocated())
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------- #
# Strategy
# --------------------------------------------------------------------------- #
class DiffusionAccelerationStrategy:
    """One instance per request (or per rank of one request)."""

    def __init__(self) -> None:
        self.cfg: AccelerationConfig = AccelerationConfig(enabled=False)
        self.context: Optional[RequestContext] = None
        self.state: Optional[_RequestState] = None
        self.logs: List[Dict[str, Any]] = []
        self.log_sink: Optional[Callable[[Dict[str, Any]], None]] = None
        self._initialized = False
        self._consensus_groups: List[Any] = []
        self._world_size = 1
        self._rank = 0

    # --------------------------------------------------------------- lifecycle
    def _verify_config_consensus(self, groups: Sequence[Any], fingerprint: str) -> None:
        """Verify every rank in each consensus group runs the same config."""

        for group in groups:
            world = int(getattr(group, "world_size", 1))
            if world <= 1:
                continue
            if hasattr(group, "allgather_config"):
                seen = group.allgather_config(fingerprint)
                if len(seen) != world or any(value != fingerprint for value in seen):
                    raise ConfigError(
                        "config fingerprint mismatch across ranks: "
                        f"local={fingerprint} seen={list(seen)}"
                    )
                continue
            value = int(fingerprint, 16)
            device = getattr(group, "device", torch.device("cpu"))
            for shift in (0, 16, 32, 48):
                chunk = (value >> shift) & 0xFFFF
                flag = torch.tensor([chunk], dtype=torch.int64, device=device)
                group.allreduce(flag)
                if int(flag.item()) != chunk * world:
                    raise ConfigError(
                        "config fingerprint mismatch across ranks "
                        f"(chunk {shift // 16})"
                    )

    def initialize(
        self,
        request_id: str,
        config: AccelerationConfig,
        t_video: torch.Tensor | Sequence[float],
        t_audio: torch.Tensor | Sequence[float],
        condition_rows: int | Sequence[int],
        target_spatial_grid: Sequence[int],
        *,
        consensus_groups: Optional[Sequence[Any]] = None,
        rank: int = 0,
        world_size: int = 1,
        log_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> RequestContext:
        if not isinstance(request_id, str) or not request_id:
            raise ConfigError("request_id must be a non-empty string")
        if not isinstance(config, AccelerationConfig):
            raise ConfigError("config must be an AccelerationConfig")
        cfg = config.validate()

        tv = self._validate_time_grid("t_video", t_video)
        ta = self._validate_time_grid("t_audio", t_audio)
        if len(tv) != len(ta):
            raise ConfigError(
                f"t_video and t_audio must have equal length num_steps+1, got {len(tv)} and {len(ta)}"
            )
        if len(tv) < 2:
            raise ConfigError("time grid must contain at least one step (length >= 2)")
        num_steps = len(tv) - 1

        if isinstance(condition_rows, (int,)) and not isinstance(condition_rows, bool):
            cond = (int(condition_rows), int(condition_rows))
        else:
            try:
                cond_list = [int(v) for v in condition_rows]  # type: ignore[union-attr]
            except Exception as exc:  # noqa: BLE001
                raise ConfigError("condition_rows must be an int or a pair of ints") from exc
            if len(cond_list) != 2:
                raise ConfigError("condition_rows must be (video_condition_rows, audio_condition_rows)")
            cond = (cond_list[0], cond_list[1])
        if any(v < 0 for v in cond):
            raise ConfigError("condition_rows must be >= 0")

        grid_list = [int(v) for v in target_spatial_grid]
        if len(grid_list) != 3 or any(v < 1 for v in grid_list):
            raise ConfigError("target_spatial_grid must be three positive ints (t,h,w)")
        grid = (grid_list[0], grid_list[1], grid_list[2])

        if world_size < 1 or not (0 <= rank < world_size):
            raise ConfigError("rank/world_size are inconsistent")

        groups = list(consensus_groups or [])
        for g in groups:
            if not (hasattr(g, "allreduce") and hasattr(g, "world_size")):
                raise ConfigError("consensus_groups entries must expose allreduce(tensor) and world_size")
        if cfg.enabled:
            self._verify_config_consensus(groups, cfg.fingerprint())
        self.cfg = cfg
        self._consensus_groups = groups
        self._rank = int(rank)
        self._world_size = int(world_size)
        self.log_sink = log_sink
        self.logs = []

        self.state = _RequestState(
            request_id=request_id,
            enabled=cfg.enabled,
            num_steps=num_steps,
            cond_video=cond[0],
            cond_audio=cond[1],
            grid=grid,
            t_video=tv,
            t_audio=ta,
            anchors={"video": deque(maxlen=2), "audio": deque(maxlen=2)} if cfg.enabled else {},
            accum=(
                {"video": _IntegralAccumulator(), "audio": _IntegralAccumulator()}
                if cfg.enabled
                else {}
            ),
            ref_spectrum=None,
        )
        context = RequestContext(
            request_id=request_id,
            enabled=cfg.enabled,
            config=cfg,
            config_fingerprint=cfg.fingerprint(),
            num_steps=num_steps,
            condition_rows=cond,
            target_spatial_grid=grid,
            rank=self._rank,
            world_size=self._world_size,
        )
        self.context = context
        self._initialized = True
        return context

    def reset(self) -> None:
        """Release all algorithm cache and temporary tensors.  Idempotent."""

        st = self.state
        if st is not None:
            for dq in st.anchors.values():
                dq.clear()
            st.anchors.clear()
            st.accum.clear()
            st.ref_spectrum = None
            st.pending_decision = None
            st.pending_probe = None
            st.pending_estimate = None
            st.pending_correction = None
            st.pending_anchor_state = None
            st.pending_full_shapes = None
        if st is not None:
            st.stage = "idle"
        self.state = None
        self.context = None
        self._initialized = False
        self._consensus_groups = []

    def __enter__(self) -> "DiffusionAccelerationStrategy":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.reset()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _validate_time_grid(name: str, grid: torch.Tensor | Sequence[float]) -> List[float]:
        try:
            t = torch.as_tensor(grid, dtype=torch.float64).reshape(-1)
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"{name} must be a 1-D numeric sequence") from exc
        if t.numel() < 2:
            raise ConfigError(f"{name} must have length num_steps+1 >= 2")
        values = [float(v) for v in t.tolist()]
        if not all(math.isfinite(v) for v in values):
            raise ConfigError(f"{name} contains non-finite values")
        diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
        eps = 1e-12
        if any(d > eps for d in diffs) and any(d < -eps for d in diffs):
            raise ConfigError(f"{name} must be monotonic (time direction and step sizes preserved)")
        return values

    def _ensure_ready(self) -> _RequestState:
        if not self._initialized or self.state is None:
            raise StrategyStateError("strategy is not initialized (or was reset)")
        return self.state

    def _invalidate_cache(self) -> None:
        st = self.state
        if st is None:
            return
        for dq in st.anchors.values():
            dq.clear()
        st.ref_spectrum = None
        for acc in st.accum.values():
            acc.A = None
            acc.B = 0.0
            acc.S = 0.0
            acc.count = 0
        st.pending_correction = None
        st.pending_estimate = None
        st.pending_probe = None
        st.pending_anchor_state = None
        st.segment_closed = True
        st.last_segment_reuse_count = 0

    def _clear_segment(self) -> None:
        st = self._ensure_ready()
        for acc in st.accum.values():
            acc.A = None
            acc.B = 0.0
            acc.S = 0.0
            acc.count = 0
        st.pending_correction = None

    def active_tensor_bytes(self) -> int:
        return tensor_bytes(self.state) if self.state is not None else 0

    def cache_bytes(self) -> int:
        """Explicit algorithm-cache bytes (anchors, spectrum, accumulators)."""

        st = self.state
        if st is None or not st.enabled:
            return 0
        total = 0
        for dq in st.anchors.values():
            for a in dq:
                total += tensor_bytes(a)
        total += tensor_bytes(st.ref_spectrum)
        for acc in st.accum.values():
            total += tensor_bytes(acc.A)
        total += tensor_bytes(st.pending_correction)
        total += tensor_bytes(st.pending_estimate)
        total += tensor_bytes(st.pending_probe)
        total += tensor_bytes(st.pending_anchor_state)
        return total

    # ------------------------------------------------------------- DiT wrapper
    def _run_dit(
        self,
        dit_fn: Callable[[], Tuple[torch.Tensor, torch.Tensor]],
        full_video_shape: Tuple[int, ...],
        full_audio_shape: Tuple[int, ...],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not callable(dit_fn):
            raise TypeError("dit_fn must be callable and is invoked only on refresh")
        result = dit_fn()
        if not isinstance(result, tuple) or len(result) != 2:
            raise InvalidVelocityError("dit_fn must return (video_velocity, audio_velocity)")
        vv, av = result
        if not isinstance(vv, torch.Tensor) or not isinstance(av, torch.Tensor):
            raise InvalidVelocityError("dit_fn must return two tensors")
        if tuple(vv.shape) != tuple(full_video_shape):
            self._invalidate_cache()
            raise InvalidVelocityError(
                f"video velocity shape {tuple(vv.shape)} != latent shape {tuple(full_video_shape)}"
            )
        if tuple(av.shape) != tuple(full_audio_shape):
            self._invalidate_cache()
            raise InvalidVelocityError(
                f"audio velocity shape {tuple(av.shape)} != latent shape {tuple(full_audio_shape)}"
            )
        if not torch.isfinite(vv).all() or not torch.isfinite(av).all():
            self._invalidate_cache()
            raise InvalidVelocityError("native DiT returned a non-finite velocity")
        return vv.detach(), av.detach()

    # ---------------------------------------------------------------- consensus
    def _sync_refresh(self, local_refresh: bool) -> bool:
        if not self.cfg.enabled:
            return True
        any_refresh = bool(local_refresh)
        # One pass over the groups only propagates a refresh forward through
        # the list order.  With G groups, an adverse ordering (e.g. SP={0,1}
        # then CFG={1,2} with only rank 2 refreshing) needs a second pass to
        # reach rank 0.  Run exactly world_size-1 passes on every rank: the
        # pass count comes from the shared world_size (not the local group
        # count, which differs between ranks in asymmetric topologies), every
        # rank executes the same collectives in the same order, and N-1 passes
        # cover any path of at most N-1 group edges in an N-rank graph.
        group_list = list(self._consensus_groups)
        for _ in range(max(0, self._world_size - 1)):
            for group in group_list:
                if getattr(group, "world_size", 1) <= 1:
                    continue
                device = getattr(group, "device", torch.device("cpu"))
                flag = torch.tensor([1 if any_refresh else 0], dtype=torch.int64, device=device)
                group.allreduce(flag)
                if int(flag.item()) > 0:
                    any_refresh = True
        return any_refresh

    # ------------------------------------------------------------------ SGVE
    def _estimate_stream(self, modality: str, step: int) -> Tuple[Optional[torch.Tensor], Optional[str]]:
        st = self.state
        assert st is not None
        anchors = st.anchors[modality]
        if len(anchors) < 2:
            return None, "sgve_no_history"
        a0, a1 = anchors[-2], anchors[-1]
        dt = a1.time - a0.time
        if not math.isfinite(dt) or abs(dt) <= self.cfg.time_epsilon:
            return None, "sgve_time_gap"
        t = (st.t_video if modality == "video" else st.t_audio)[step]
        ratio = (t - a1.time) / dt
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > self.cfg.max_extrapolation_ratio:
            return None, "sgve_time_gap"
        vhat = a1.velocity + (a1.velocity - a0.velocity) * float(ratio)
        if not torch.isfinite(vhat).all():
            return None, "sgve_invalid"
        scale = max(
            float(a1.velocity.abs().max().item()),
            float(a0.velocity.abs().max().item()),
            self.cfg.eps,
        )
        if float(vhat.abs().max().item()) > self.cfg.estimate_relative_bound * scale:
            return None, "sgve_invalid"
        return vhat, None

    def _estimate_both(self, step: int) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[str]]:
        vhat_v, err_v = self._estimate_stream("video", step)
        if err_v is not None:
            return None, err_v
        vhat_a, err_a = self._estimate_stream("audio", step)
        if err_a is not None:
            return None, err_a
        assert vhat_v is not None and vhat_a is not None
        return (vhat_v, vhat_a), None

    # ------------------------------------------------------------ before_step
    def before_step(
        self,
        step: int,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        conditioning: Any = None,
        dit_fn: Optional[Callable[[], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> StepDecision:
        st = self._ensure_ready()
        if not isinstance(step, int) or isinstance(step, bool):
            raise StepOrderError("step must be an int")
        if step != st.next_step:
            raise StepOrderError(f"expected step {st.next_step}, got {step}")
        if st.stage != "idle":
            raise StepOrderError(f"before_step called while stage={st.stage}; previous step not verified")
        if dit_fn is None:
            raise TypeError("before_step requires dit_fn (native DiT closure)")
        if not isinstance(video_latent, torch.Tensor) or not isinstance(audio_latent, torch.Tensor):
            raise StrategyStateError("video_latent/audio_latent must be tensors")
        # ``conditioning`` is accepted read-only and must never be used to pick
        # the branch (no prompt/sample-id conditioning of the gate).
        _ = conditioning

        t_start = time.perf_counter()
        st.step_started_at = t_start
        st.phase_ms = {}
        st.current_step = step
        st.current_branch = None
        st.current_reason = None
        st.pending_decision = None
        st.pending_probe = None
        st.pending_estimate = None
        st.pending_correction = None
        st.pending_anchor_state = None
        st.segment_closed = False
        st.last_raic_applied = False
        st.last_raic_valid = False
        st.last_raic_skip_reason = ""
        st.apply_done = False
        st.stage = "in_step"
        st.video_dtype = video_latent.dtype
        st.audio_dtype = audio_latent.dtype
        st.pending_full_shapes = (tuple(video_latent.shape), tuple(audio_latent.shape))

        cfg = self.cfg
        if not cfg.enabled:
            vv, av = self._run_dit(
                dit_fn, tuple(video_latent.shape), tuple(audio_latent.shape)
            )
            dec = StepDecision(
                step=step,
                branch="refresh",
                reason="disabled",
                video_velocity=vv,
                audio_velocity=av,
                gate_score=None,
                threshold=0.0,
                local_branch="refresh",
                local_reason="disabled",
                reused_before=0,
            )
            st.pending_decision = dec
            st.current_branch = "refresh"
            st.current_reason = "disabled"
            st.phase_ms["before"] = (time.perf_counter() - t_start) * 1e3
            st.stage = "before_done"
            return dec

        # ---- enabled path: shape / finite checks ---------------------------
        state_valid = True
        shape_ok = True
        grid_rows = st.grid[0] * st.grid[1] * st.grid[2]
        if video_latent.dim() != 3 or audio_latent.dim() != 3:
            shape_ok = False
        elif video_latent.size(1) < st.cond_video or audio_latent.size(1) < st.cond_audio:
            shape_ok = False
        elif video_latent.size(1) == st.cond_video or audio_latent.size(1) == st.cond_audio:
            shape_ok = False
        elif video_latent.size(1) - st.cond_video != grid_rows:
            shape_ok = False
        if not shape_ok:
            state_valid = False
            self._invalidate_cache()
            local_refresh, reason, score, probe, estimate = True, "state_shape_invalid", None, None, None
        elif not torch.isfinite(video_latent).all() or not torch.isfinite(audio_latent).all():
            state_valid = False
            self._invalidate_cache()
            local_refresh, reason, score, probe, estimate = True, "state_invalid", None, None, None
        else:
            local_refresh, reason, score, probe, estimate = self._decide(step, video_latent, audio_latent)
        if cfg.force_final_refresh and step == st.num_steps - 1 and not local_refresh:
            local_refresh = True
            reason = "final_refresh"
            estimate = None

        local_branch = "refresh" if local_refresh else "reuse"
        local_reason_value = reason
        st.phase_ms["gate_estimate"] = (time.perf_counter() - t_start) * 1e3

        # ---- all-rank branch consensus before DiT ---------------------------
        t_c = time.perf_counter()
        agreed_refresh = self._sync_refresh(local_refresh)
        st.phase_ms["consensus"] = (time.perf_counter() - t_c) * 1e3
        if agreed_refresh and not local_refresh:
            local_refresh = True
            reason = "rank_fallback"
            estimate = None
        st.phase_ms["gate"] = st.phase_ms.get("gate_estimate", 0.0)

        if local_refresh:
            # Probe is needed on refresh to refresh the reference fingerprint.
            if state_valid and probe is None:
                try:
                    probe = spectral_probe(
                        video_latent[:, st.cond_video:, :], st.grid, eps=cfg.eps
                    )
                    if probe is None or not torch.isfinite(probe).all():
                        probe = None
                except ValueError:
                    probe = None
            vv, av = self._run_dit(
                dit_fn, tuple(video_latent.shape), tuple(audio_latent.shape)
            )
            dec = StepDecision(
                step=step,
                branch="refresh",
                reason=reason,
                video_velocity=vv,
                audio_velocity=av,
                gate_score=score,
                threshold=cfg.threshold,
                local_branch=local_branch,
                local_reason=local_reason_value,
                reused_before=st.accum["video"].count if st.accum else 0,
            )
            st.pending_estimate = None
            st.pending_probe = probe if state_valid else None
            st.pending_state_valid = state_valid
            if state_valid:
                st.pending_anchor_state = (
                    video_latent[:, st.cond_video:, :].detach().to(torch.float32).clone(),
                    audio_latent[:, st.cond_audio:, :].detach().to(torch.float32).clone(),
                )
        else:
            assert estimate is not None
            dec = StepDecision(
                step=step,
                branch="reuse",
                reason=reason,
                video_velocity=None,
                audio_velocity=None,
                gate_score=score,
                threshold=cfg.threshold,
                local_branch=local_branch,
                local_reason=reason,
                reused_before=st.accum["video"].count if st.accum else 0,
            )
            st.pending_estimate = estimate
            st.pending_probe = probe
            st.pending_state_valid = True
        st.pending_decision = dec
        st.current_branch = dec.branch
        st.current_reason = dec.reason
        st.phase_ms["before"] = (time.perf_counter() - t_start) * 1e3
        st.stage = "before_done"
        return dec

    def _decide(
        self,
        step: int,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
    ) -> Tuple[bool, str, Optional[float], Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Local gate + SGVE decision before consensus.  Returns (refresh, reason, score, probe, estimate)."""

        st = self.state
        assert st is not None
        gen_video = video_latent[:, st.cond_video:, :]
        if not st.anchors.get("video") or st.ref_spectrum is None:
            return True, "cache_not_ready", None, None, None
        try:
            probe = spectral_probe(gen_video, st.grid, eps=self.cfg.eps)
        except ValueError:
            return True, "gate_shape", None, None, None
        if probe is None or not torch.isfinite(probe).all():
            st.ref_spectrum = None
            return True, "gate_invalid", None, None, None
        score = spectral_distance(probe, st.ref_spectrum, self.cfg.power)
        if not math.isfinite(score):
            st.ref_spectrum = None
            return True, "gate_invalid", None, None, None
        if score >= self.cfg.threshold:
            return True, "spectral_change", score, probe, None
        estimate, err = self._estimate_both(step)
        if err is not None:
            return True, err, score, probe, None
        return False, "spectral_stable", score, probe, estimate

    # ------------------------------------------------------------- after_step
    def after_step(self, step: int, decision: StepDecision) -> AfterStepResult:
        st = self._ensure_ready()
        if not isinstance(decision, StepDecision) or decision.step != step:
            raise StepOrderError(f"after_step got decision for step {getattr(decision, 'step', None)}, expected {step}")
        if st.current_step != step or st.pending_decision is not decision:
            raise StepOrderError(f"after_step called out of order for step {step}")
        if st.stage != "before_done":
            raise StepOrderError(f"after_step called while stage={st.stage}")
        t_start = time.perf_counter()
        cfg = self.cfg

        if not cfg.enabled:
            if decision.video_velocity is None or decision.audio_velocity is None:
                raise StepOrderError("disabled after_step requires true velocities on refresh")
            res = AfterStepResult(
                video_velocity=decision.video_velocity,
                audio_velocity=decision.audio_velocity,
                correction=None,
                raic_applied=False,
                segment_reuse_count=0,
            )
            st.phase_ms["after"] = (time.perf_counter() - t_start) * 1e3
            st.stage = "after_done"
            return res

        assert st.pending_full_shapes is not None
        full_v_shape, full_a_shape = st.pending_full_shapes

        if decision.branch == "refresh":
            vv, av = decision.video_velocity, decision.audio_velocity
            if vv is None or av is None:
                raise StepOrderError("refresh decision must carry true velocities")
            if tuple(vv.shape) != full_v_shape or tuple(av.shape) != full_a_shape:
                self._invalidate_cache()
                raise InvalidVelocityError("refresh velocity shape mismatch with latent")
            if not torch.isfinite(vv).all() or not torch.isfinite(av).all():
                self._invalidate_cache()
                raise InvalidVelocityError("refresh velocity contains non-finite values")

            gen_vv = vv[:, st.cond_video:, :].detach().to(torch.float32)
            gen_av = av[:, st.cond_audio:, :].detach().to(torch.float32)

            correction: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            segment_len = st.accum["video"].count if st.accum else 0
            if st.pending_state_valid and segment_len > 0:
                corr, skip_reason = self._compute_raic(step, gen_vv, gen_av)
                if corr is not None:
                    correction = corr
                    st.pending_correction = corr
                    st.last_raic_applied = True
                    st.last_raic_valid = True
                    st.last_raic_skip_reason = ""
                else:
                    st.last_raic_applied = False
                    st.last_raic_valid = False
                    st.last_raic_skip_reason = skip_reason
            elif segment_len == 0:
                st.last_raic_skip_reason = "no_reuse_segment"
            else:
                st.last_raic_skip_reason = "state_invalid"
            st.last_segment_reuse_count = segment_len

            if st.pending_state_valid:
                # Append true anchors AFTER the correction computation.
                video_anchor_state = st.pending_anchor_state[0] if st.pending_anchor_state else None
                audio_anchor_state = st.pending_anchor_state[1] if st.pending_anchor_state else None
                if video_anchor_state is None or audio_anchor_state is None:
                    raise StrategyStateError("missing refresh state snapshot")
                if video_anchor_state.shape != gen_vv.shape or audio_anchor_state.shape != gen_av.shape:
                    self._invalidate_cache()
                    raise InvalidVelocityError("refresh state snapshot shape mismatch")
                if not torch.isfinite(video_anchor_state).all() or not torch.isfinite(audio_anchor_state).all():
                    self._invalidate_cache()
                    raise InvalidVelocityError("refresh state snapshot contains non-finite values")
                st.anchors["video"].append(
                    _Anchor(time=st.t_video[step], state=video_anchor_state, velocity=gen_vv.clone())
                )
                st.anchors["audio"].append(
                    _Anchor(time=st.t_audio[step], state=audio_anchor_state, velocity=gen_av.clone())
                )
                st.ref_spectrum = st.pending_probe
                # The anchor and ref_spectrum now own these tensors; drop the
                # duplicate pending references so cache_bytes() is not double-counted.
                st.pending_probe = None
                st.pending_anchor_state = None
            else:
                # Invalid state must not enter the true history.
                self._invalidate_cache()
            st.segment_closed = True
            st.pending_estimate = None
            res = AfterStepResult(
                video_velocity=vv,
                audio_velocity=av,
                correction=correction,
                raic_applied=st.last_raic_applied,
                segment_reuse_count=segment_len,
            )
            st.phase_ms["after"] = (time.perf_counter() - t_start) * 1e3
            st.stage = "after_done"
            return res

        # ---- reuse branch ---------------------------------------------------
        if decision.branch != "reuse":
            raise StrategyStateError(f"unknown branch {decision.branch!r}")
        if decision.video_velocity is not None or decision.audio_velocity is not None:
            raise StepOrderError("reuse decision must carry null velocities")
        if st.pending_estimate is None:
            raise StrategyStateError("reuse branch without a validated SGVE estimate")
        vhat_v, vhat_a = st.pending_estimate
        for modality, vhat, times in (
            ("video", vhat_v, st.t_video),
            ("audio", vhat_a, st.t_audio),
        ):
            anchors = st.anchors[modality]
            if not anchors:
                raise StrategyStateError("reuse without a refresh anchor")
            t_prev = anchors[-1].time
            t_cur = times[step]
            t_next = times[step + 1]
            h = t_next - t_cur
            acc = st.accum[modality]
            if acc.A is None:
                acc.A = torch.zeros_like(vhat, dtype=torch.float32)
            if not torch.isfinite(vhat).all():
                raise InvalidVelocityError("SGVE estimate became non-finite")
            if h != 0.0:
                acc.A.add_(vhat, alpha=float(h))
                acc.B += float(h)
                acc.S += float(h) * float(t_cur - t_prev)
            acc.count += 1
        st.segment_closed = False
        st.last_segment_reuse_count = 0
        st.last_raic_applied = False
        st.last_raic_skip_reason = ""
        full_v_shape, full_a_shape = st.pending_full_shapes

        def _pad_reused_velocity(vhat: torch.Tensor, shape: Tuple[int, ...], cond: int) -> torch.Tensor:
            # SGVE estimates only cover the generated suffix; the scheduler
            # helper expects a full-row velocity tensor and ignores the
            # condition prefix, so pad it with zeros.
            if cond <= 0:
                return vhat
            prefix = torch.zeros(
                (shape[0], cond, shape[2]), dtype=vhat.dtype, device=vhat.device
            )
            return torch.cat([prefix, vhat], dim=1)

        res = AfterStepResult(
            video_velocity=_pad_reused_velocity(vhat_v, full_v_shape, st.cond_video).to(st.video_dtype),
            audio_velocity=_pad_reused_velocity(vhat_a, full_a_shape, st.cond_audio).to(st.audio_dtype),
            correction=None,
            raic_applied=False,
            segment_reuse_count=st.accum["video"].count,
        )
        st.phase_ms["after"] = (time.perf_counter() - t_start) * 1e3
        st.stage = "after_done"
        return res

    def _compute_raic(
        self,
        step: int,
        gen_vv: torch.Tensor,
        gen_av: torch.Tensor,
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], str]:
        st = self.state
        assert st is not None
        corrs: List[torch.Tensor] = []
        for modality, vk in (("video", gen_vv), ("audio", gen_av)):
            anchors = st.anchors[modality]
            if not anchors:
                return None, "no_anchor"
            prev = anchors[-1]
            t_prev = prev.time
            t_k = (st.t_video if modality == "video" else st.t_audio)[step]
            gap = t_k - t_prev
            if not math.isfinite(gap) or abs(gap) <= self.cfg.time_epsilon:
                return None, "gap_too_small"
            acc = st.accum[modality]
            if acc.A is None or acc.count == 0:
                return None, "no_accumulated_reuse"
            if vk.shape != acc.A.shape:
                return None, "shape_mismatch"
            err = acc.A - acc.B * prev.velocity - (acc.S / gap) * (vk - prev.velocity)
            corr = -self.cfg.raic_gain * err
            if not torch.isfinite(corr).all():
                return None, "non_finite"
            # Safety: a correction larger than the accumulated absolute drift
            # indicates an inconsistent anchor history; drop it.
            bound = (abs(acc.B) + abs(acc.S / gap) * 2.0) * max(
                float(prev.velocity.abs().max().item()), float(vk.abs().max().item()), self.cfg.eps
            )
            if float(corr.abs().max().item()) > 4.0 * bound + self.cfg.eps:
                return None, "bound_exceeded"
            corrs.append(corr.detach())
        return (corrs[0], corrs[1]), ""

    # ----------------------------------------------------------- scheduler_step
    def scheduler_step(
        self,
        step: int,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        video_velocity: torch.Tensor,
        audio_velocity: torch.Tensor,
        video_timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
        video_scheduler: Any,
        audio_scheduler: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self._ensure_ready()
        if st.current_step != step:
            raise StepOrderError(f"scheduler_step for step {step} before before_step/after_step")
        if st.stage != "after_done":
            raise StepOrderError(f"scheduler_step called while stage={st.stage}; expected after_done")
        t_start = time.perf_counter()
        if not st.enabled:
            # Native path: identical slicing/copy semantics to H3 pipeline.
            v_new = self._step_rows(video_latent, video_velocity, st.cond_video, video_scheduler, video_timestep)
            a_new = self._step_rows(audio_latent, audio_velocity, st.cond_audio, audio_scheduler, audio_timestep)
        else:
            if st.pending_decision is None:
                raise StepOrderError("scheduler_step without a pending decision")
            v_new = self._step_rows(video_latent, video_velocity, st.cond_video, video_scheduler, video_timestep)
            a_new = self._step_rows(audio_latent, audio_velocity, st.cond_audio, audio_scheduler, audio_timestep)
        for name, sched in (("video", video_scheduler), ("audio", audio_scheduler)):
            idx = getattr(sched, "step_index", None)
            if idx is None:
                raise StepVerificationError(f"{name} scheduler exposes no step_index")
            if int(idx) != step + 1:
                raise StepVerificationError(
                    f"{name} scheduler step_index {idx} != expected {step + 1}"
                )
        st.scheduler_steps["video"] = step + 1
        st.scheduler_steps["audio"] = step + 1
        st.cursor["video"] = step + 1
        st.cursor["audio"] = step + 1
        st.phase_ms["scheduler"] = (time.perf_counter() - t_start) * 1e3
        st.stage = "scheduler_done"
        return v_new, a_new

    @staticmethod
    def _step_rows(
        rows: torch.Tensor,
        velocity: torch.Tensor,
        cond: int,
        scheduler: Any,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        if velocity is None:
            raise StepOrderError("scheduler_step requires velocities for both modalities")
        if velocity.shape != rows.shape:
            raise StepVerificationError(
                f"velocity shape {tuple(velocity.shape)} != latent shape {tuple(rows.shape)}"
            )
        if cond > 0:
            gen = rows[:, cond:, :]
            pred = velocity[:, cond:, :]
            next_gen = scheduler.step(pred, timestep, gen)
            return torch.cat([rows[:, :cond, :], next_gen], dim=1)
        return scheduler.step(velocity, timestep, rows)

    # ---------------------------------------------------------- apply_correction
    def apply_correction(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self._ensure_ready()
        if st.stage != "scheduler_done":
            raise StepOrderError(f"apply_correction called while stage={st.stage}; expected scheduler_done")
        t_start = time.perf_counter()
        if not self.cfg.enabled:
            st.apply_done = True
            st.stage = "apply_done"
            st.phase_ms["apply"] = (time.perf_counter() - t_start) * 1e3
            return video_latent, audio_latent

        v, a = video_latent, audio_latent
        if st.pending_correction is not None:
            corr_v, corr_a = st.pending_correction
            v = self._add_correction(v, st.cond_video, corr_v)
            a = self._add_correction(a, st.cond_audio, corr_a)
            st.pending_correction = None
        if st.segment_closed:
            self._clear_segment()
            st.segment_closed = False
        st.apply_done = True
        st.stage = "apply_done"
        st.phase_ms["apply"] = (time.perf_counter() - t_start) * 1e3
        return v, a

    @staticmethod
    def _add_correction(rows: torch.Tensor, cond: int, corr: torch.Tensor) -> torch.Tensor:
        gen = rows[:, cond:, :]
        if tuple(corr.shape) != tuple(gen.shape):
            raise StepVerificationError(
                f"correction shape {tuple(corr.shape)} != generated suffix shape {tuple(gen.shape)}"
            )
        if not torch.isfinite(corr).all():
            raise InvalidVelocityError("correction contains non-finite values")
        corrected = (gen.to(torch.float32) + corr).to(gen.dtype)
        if cond > 0:
            return torch.cat([rows[:, :cond, :], corrected], dim=1)
        return corrected

    # -------------------------------------------------------------- verify_step
    def verify_step(
        self,
        step: int,
        *,
        video_scheduler: Any = None,
        audio_scheduler: Any = None,
    ) -> StepVerification:
        st = self._ensure_ready()
        errors: List[str] = []
        if step != st.next_step:
            errors.append(f"step {step} != expected step {st.next_step}")
        if st.current_step != step:
            errors.append(f"current_step {st.current_step} != {step}")
        if st.scheduler_steps["video"] != step + 1 or st.scheduler_steps["audio"] != step + 1:
            errors.append(
                f"scheduler steps video={st.scheduler_steps['video']} audio={st.scheduler_steps['audio']} != {step + 1}"
            )
        if st.cursor["video"] != st.cursor["audio"]:
            errors.append(f"trajectory cursors diverge: video={st.cursor['video']} audio={st.cursor['audio']}")
        if st.cursor["video"] != step + 1 or st.cursor["audio"] != step + 1:
            errors.append(f"trajectory cursor {st.cursor} != {step + 1}")
        for name, sched in (("video", video_scheduler), ("audio", audio_scheduler)):
            if sched is None:
                continue
            idx = getattr(sched, "step_index", None)
            if idx is None:
                errors.append(f"{name} scheduler exposes no step_index")
            elif int(idx) != step + 1:
                errors.append(f"{name} scheduler step_index {idx} != {step + 1}")
        if st.stage != "apply_done" or not st.apply_done:
            errors.append(f"apply_correction has not run for this step (stage={st.stage})")
        dec = st.pending_decision
        if dec is None or dec.step != step:
            errors.append("missing pending decision for step")
        if st.enabled and dec is not None:
            if dec.branch not in ("refresh", "reuse"):
                errors.append(f"unknown branch {dec.branch}")
        if errors:
            raise StepVerificationError("; ".join(errors))

        assert dec is not None
        if st.enabled:
            if dec.branch == "refresh":
                st.refresh_total += 1
            else:
                st.reuse_total += 1
            if st.last_raic_applied:
                st.raic_total += 1

        total_ms = (time.perf_counter() - st.step_started_at) * 1e3
        record: Dict[str, Any] = {
            "request_id": st.request_id,
            "rank": self._rank,
            "step": step,
            "branch": dec.branch,
            "reason": dec.reason,
            "local_branch": dec.local_branch,
            "local_reason": dec.local_reason,
            "gate_score": dec.gate_score,
            "threshold": dec.threshold if st.enabled else None,
            "raic_applied": bool(st.last_raic_applied) if st.enabled else False,
            "raic_valid": bool(st.last_raic_valid) if st.enabled else False,
            "raic_skip_reason": st.last_raic_skip_reason if st.enabled else "",
            "segment_reuse_count": int(st.last_segment_reuse_count) if st.enabled else 0,
            "video_time": st.t_video[step],
            "audio_time": st.t_audio[step],
            "video_span": st.t_video[step + 1] - st.t_video[step],
            "audio_span": st.t_audio[step + 1] - st.t_audio[step],
            "refresh_total": st.refresh_total,
            "reuse_total": st.reuse_total,
            "raic_total": st.raic_total,
            "phase_ms": {k: round(float(v), 4) for k, v in st.phase_ms.items()},
            "step_ms": round(total_ms, 4),
        }
        # Memory accounting is recorded at segment boundaries to keep the
        # per-step log cheap; full per-request numbers go to summary().
        if step == 0 or step == st.num_steps - 1:
            record["cache_bytes"] = self.cache_bytes() if st.enabled else 0
            record["active_tensor_bytes"] = self.active_tensor_bytes() if st.enabled else 0
            record["device_allocated_bytes"] = _device_allocated_bytes()
            record["device_peak_allocated_bytes"] = _device_peak_allocated_bytes()
            record["rss_bytes"] = _rss_bytes()
        if st.enabled and self.cfg.log_steps:
            self.logs.append(record)
            if self.log_sink is not None:
                self.log_sink(record)
        st.next_step += 1
        st.stage = "idle"
        st.pending_decision = None
        st.pending_probe = None
        st.pending_estimate = None
        st.pending_anchor_state = None
        verification = StepVerification(
            step=step,
            branch=dec.branch,
            reason=dec.reason,
            video_scheduler_steps=st.scheduler_steps["video"],
            audio_scheduler_steps=st.scheduler_steps["audio"],
            video_cursor=st.cursor["video"],
            audio_cursor=st.cursor["audio"],
        )
        return verification

    # ----------------------------------------------------------------- reporting
    def export_jsonl(self, path: str) -> int:
        with open(path, "w", encoding="utf-8") as handle:
            for record in self.logs:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return len(self.logs)

    def summary(self) -> Dict[str, Any]:
        st = self.state
        if st is None:
            return {"initialized": False}
        return {
            "request_id": st.request_id,
            "enabled": st.enabled,
            "num_steps": st.num_steps,
            "refresh_total": st.refresh_total,
            "reuse_total": st.reuse_total,
            "raic_total": st.raic_total,
            "cache_bytes": self.cache_bytes(),
            "active_tensor_bytes": self.active_tensor_bytes(),
        }
