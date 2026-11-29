"""Perception service for the runtime: frozen encoders -> observations.

The runtime should not care which encoder produced an observation. This
service selects the encoder pair, loads the matching projection heads, and
returns the same ``Observation`` objects used by the tracker/entity layer.

Default (row 1 of the gap table): frozen DINOv2 vision + tactile MLP with the
calibrated projection from the encoder-priority experiment. SmallCNN + the
original projection is the fallback. CLIP/VLM require weights that are not in
the local cache; the service records that rather than pretending.

A missing encoder/projection/metrics artifact raises ``FileNotFoundError`` by
default; the message names the absolute path and the fallback.  An artifact
that exists but cannot be parsed (``torch.load``/``json`` error) raises
``RuntimeError`` with the path and original exception.  Set
``PSS_ALLOW_FALLBACK=1`` (or ``PerceptionConfig(allow_fallback=True)``) to
restore the previous silent fallback to SmallCNN + the original projection.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

from pss.encoders.registry import build_tactile_encoder, build_vision_encoder
from pss.memory.perception import PoseNoise, extract_frame, load_perception_models

BASE_EXPERTS = "checkpoints/category_pretrain_experts"
BASE_PROJECTION = "checkpoints/phase45_projection"
DINOV2_PROJECTION = "checkpoints/encoder_priority/dinov2/projection"

FALLBACK_ENV = "PSS_ALLOW_FALLBACK"


def _env_allows_fallback() -> bool:
    """Whether ``PSS_ALLOW_FALLBACK=1`` restores the legacy fallback."""
    return os.environ.get(FALLBACK_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PerceptionConfig:
    vision: str = "dinov2"
    tactile: str = "mlp"
    projection_dir: str = DINOV2_PROJECTION
    allow_fallback: bool = False


class PerceptionService:
    def __init__(
        self,
        config: PerceptionConfig | None = None,
        device: str | None = None,
        noise: PoseNoise | None = None,
        calibration: "CalibrationService | None" = None,
        audit=None,
    ):
        self.config = config or PerceptionConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.noise = noise or PoseNoise(seed=0, enabled=False)
        # Opt-in.  With ``None`` the service behaves exactly as before and uses
        # the static checkpoint weights, so existing L2 numbers are unchanged.
        self.calibration = calibration
        # Optional versioned audit sink (``CognitiveState`` or any object with
        # ``commit``/``append``).  Admission events are written there as well
        # as kept locally, so rejection is visible in the runtime's audit chain.
        self.audit = audit
        self.models = None
        self.fallback = False
        self.error = ""
        # Admission is part of the expert contract, so failures are recorded
        # as events (not just a string) and surfaced through ``describe()``.
        self.admission_events: list[dict] = []
        self._load()

    def attach_audit(self, audit, *, replay: bool = False) -> None:
        """Attach (or replace) the audit sink.

        ``replay=True`` writes admission events already collected during
        construction into the new sink; leave it false when the sink will only
        receive future events.
        """
        self.audit = audit
        if replay and audit is not None:
            for event in list(getattr(self, "admission_events", [])):
                self._emit_audit(event)

    def _emit_audit(self, event: dict) -> None:
        sink = getattr(self, "audit", None)
        if sink is None:
            return
        target = f"{event.get('modality', '')}:{event.get('kind', '')}".strip(":")
        reason = str(event.get("reason", ""))
        if hasattr(sink, "commit"):
            sink.commit(
                str(event.get("event", "expert_event")),
                target,
                after=dict(event),
                actor="perception",
                reason=reason,
            )
        elif hasattr(sink, "append"):
            sink.append(dict(event))
        elif callable(sink):
            sink(dict(event))

    def _record_event(self, event: dict) -> None:
        self.admission_events.append(event)
        self._emit_audit(event)

    def _record_admission(self, modality: str, kind: str, *, ok: bool, error=None) -> None:
        self._record_event(
            {
                "event": "expert_admitted" if ok else "expert_rejected",
                "modality": modality,
                "kind": str(kind),
                "ok": bool(ok),
                "reason": "" if error is None else f"{type(error).__name__}: {error}",
            }
        )

    def _build(self, modality: str, kind: str, factory):
        """Run one registry builder, recording admission success or rejection."""
        try:
            encoder = factory()
        except Exception as exc:
            self._record_admission(modality, kind, ok=False, error=exc)
            raise
        self._record_admission(modality, kind, ok=True)
        return encoder

    def _allow_fallback(self) -> bool:
        """Explicit config or ``PSS_ALLOW_FALLBACK=1`` enables fallback."""
        return bool(self.config.allow_fallback) or _env_allows_fallback()

    def _corrupt_error(self, path, exc: Exception) -> RuntimeError:
        """``RuntimeError`` for an artifact that exists but cannot be parsed."""
        return RuntimeError(
            f"corrupt perception artifact: {Path(path).resolve()} could not be "
            f"loaded ({type(exc).__name__}: {exc}); set {FALLBACK_ENV}=1 to "
            "allow the silent fallback"
        )

    def _load(self) -> None:
        projection = self.config.projection_dir
        projection_weights = Path(projection, "vision.pt")
        artifact_phase = False
        try:
            vision = self._build(
                "vision",
                self.config.vision,
                lambda: build_vision_encoder(
                    self.config.vision,
                    expert_dir=BASE_EXPERTS,
                    device=self.device,
                ),
            )
            tactile = self._build(
                "tactile",
                self.config.tactile,
                lambda: build_tactile_encoder(
                    self.config.tactile,
                    expert_dir=BASE_EXPERTS,
                    device=self.device,
                ),
            )
            if not projection_weights.exists():
                raise FileNotFoundError(
                    f"required perception artifact not found: "
                    f"{projection_weights.resolve()} "
                    f"(fallback: {BASE_PROJECTION}; set {FALLBACK_ENV}=1 "
                    f"to allow the silent fallback)"
                )
            artifact_phase = True
            self.models = load_perception_models(
                BASE_EXPERTS,
                projection,
                device=self.device,
                vision_expert=vision,
                tactile_expert=tactile,
            )
            self.models.weights = self._load_weights(projection)
        except Exception as exc:
            if not self._allow_fallback():
                if isinstance(exc, FileNotFoundError):
                    # Missing-artifact behavior is unchanged.
                    raise
                if str(exc).startswith("corrupt perception artifact:"):
                    # Already names the exact corrupt file (e.g. metrics.json).
                    raise
                if not artifact_phase:
                    # Encoder construction / admission errors are not
                    # artifact corruption; let the caller see them as-is.
                    raise
                raise self._corrupt_error(projection_weights, exc) from exc
            warnings.warn(
                f"perception: {type(exc).__name__}: {exc}; falling back to "
                f"{BASE_EXPERTS} + {BASE_PROJECTION} because "
                f"{FALLBACK_ENV}=1/allow_fallback=True",
                RuntimeWarning,
                stacklevel=2,
            )
            self.fallback = True
            self.error = f"{type(exc).__name__}: {exc}"
            self._record_event(
                {
                    "event": "admission_fallback",
                    "modality": "",
                    "kind": "",
                    "ok": False,
                    "reason": self.error,
                }
            )
            self.models = load_perception_models(
                BASE_EXPERTS, BASE_PROJECTION, device=self.device
            )
            self._record_event(
                {
                    "event": "fallback_admitted",
                    "modality": "",
                    "kind": "smallcnn+mlp",
                    "ok": True,
                    "reason": "",
                }
            )

    def _load_weights(self, projection: str) -> dict | None:
        import json

        candidates = [
            Path(projection).parent / "prototypes" / "metrics.json",
            Path("checkpoints/phase45_prototypes/metrics.json"),
        ]
        found = False
        for path in candidates:
            if not path.exists():
                continue
            found = True
            try:
                metrics = json.loads(path.read_text(encoding="utf-8"))
                tuned = metrics.get("weights")
                single = metrics.get("single_modality") or {}
                reliability = {
                    modality: float(scores["test_acc"])
                    for modality, scores in single.items()
                    if isinstance(scores, dict) and scores.get("test_acc") is not None
                }
            except Exception as exc:
                if not self._allow_fallback():
                    raise self._corrupt_error(path, exc) from exc
                warnings.warn(
                    f"perception: {path.resolve()} exists but could not be "
                    f"parsed ({type(exc).__name__}: {exc}); ignoring reliability "
                    f"weights because {FALLBACK_ENV}=1/allow_fallback=True",
                    RuntimeWarning,
                    stacklevel=3,
                )
                continue
            if tuned:
                return dict(tuned)
            if reliability:
                return reliability
        if found:
            # An existing artifact with no usable weights keeps the old result.
            return None
        if not self._allow_fallback():
            raise FileNotFoundError(
                "required perception artifact not found: "
                + ", ".join(str(p.resolve()) for p in candidates)
                + f" (fallback: no reliability weights; set {FALLBACK_ENV}=1 "
                "to allow the silent fallback)"
            )
        warnings.warn(
            "perception: no prototype metrics found at "
            + ", ".join(str(p.resolve()) for p in candidates)
            + "; falling back to no reliability weights because "
            f"{FALLBACK_ENV}=1/allow_fallback=True",
            RuntimeWarning,
            stacklevel=3,
        )
        return None

    def observe(self, sample, frame: int, *, timings=None, t_ref=None):
        """Build observations for one frame.

        ``timings`` maps ``modality -> (t_capture, t_arrival)`` in seconds;
        real drivers pass it so stale filtering uses sensor time rather than
        the frame index.
        """
        if self.models is None:
            raise RuntimeError("perception service has no models")
        return extract_frame(
            sample,
            frame,
            self.models,
            self.noise,
            timings=timings,
            t_ref=t_ref,
        )

    def attach_calibration(self, calibration: "CalibrationService | None") -> None:
        """Enable or disable streaming calibration without rebuilding models."""
        self.calibration = calibration

    def update_calibration(self, window, holdout=None, *, force_gate: bool = False):
        """Feed one labelled window to the streaming calibrator.

        On success the runtime's recognition weights are replaced by the
        pipeline's reliability, so the next ``observe`` call sees them through
        ``Observation.modality_reliability``.  Returns the pipeline record, or
        ``None`` when calibration is not attached.
        """
        if self.calibration is None:
            return None
        record = self.calibration.update(window, holdout, force_gate=force_gate)
        reliability = dict(self.calibration.params().reliability)
        if reliability and self.models is not None:
            self.models.weights = reliability
        return record

    def confidence(self, fused_top1: float) -> float:
        """Calibrated confidence for a fused top-1 score (map channel)."""
        if self.calibration is None:
            return float("nan")
        return self.calibration.confidence(fused_top1)

    def describe(self) -> dict:
        projection = self.config.projection_dir if not self.fallback else BASE_PROJECTION
        from pss.contracts.modality import get_modalities, get_spec

        supported = ("vision", "tactile", "geometry")
        active = [m for m in get_modalities() if m in supported]
        inactive = [m for m in get_modalities() if m not in supported]
        calibration = {}
        metrics_path = Path(projection) / "metrics.json"
        if metrics_path.exists():
            try:
                import json

                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                calibration = {
                    "whiten_dim": metrics.get("whiten_dim"),
                    "whiten_modalities": metrics.get("whiten_modalities"),
                    "residual": metrics.get("residual"),
                    "weights": metrics.get("weights"),
                }
            except Exception:
                calibration = {}
        return {
            "vision": self.config.vision if not self.fallback else "smallcnn",
            "tactile": self.config.tactile if not self.fallback else "mlp",
            "projection": projection,
            "image_size": int(getattr(self.models.vision, "image_size", 64)),
            "device": self.device,
            "fallback": self.fallback,
            "error": self.error,
            "active_modalities": active,
            "inactive_modalities": inactive,
            "modality_versions": {
                m: get_spec(m).version for m in active if m in get_modalities()
            },
            "admission": self._admission_summary(),
            "calibration": calibration,
            "reliability": dict(getattr(self.models, "weights", None) or {}),
            "calibration_service": (
                self.calibration.describe() if self.calibration is not None else None
            ),
        }

    def _admission_summary(self) -> dict:
        events = list(getattr(self, "admission_events", []))
        return {
            "events": events,
            "rejected": [
                e for e in events if e.get("event") == "expert_rejected"
            ],
            "admitted": [
                e for e in events if e.get("event") == "expert_admitted"
            ],
        }
