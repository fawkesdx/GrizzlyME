"""Features not yet supported (spin-resolved detection / SARPES)."""

from __future__ import annotations

SPIN_DEFERRED_MSG = (
    "This helper requires a spinless model. Spinful (spin-doubled) models are supported by "
    "GrizzlyExperiment / compute_all_Mk since GrizzlyME 0.3."
)

SARPES_DEFERRED_MSG = (
    "Spin-resolved detection (SARPES, ARPES_dict['spin']) is not supported by GrizzlyME "
    "(planned for GrizzlyME v2). Use plain chinook for SARPES."
)


class GrizzlyMEv2FeatureError(NotImplementedError):
    """Raised when calling a capability reserved for GrizzlyME v2."""


def _spin_flag(obj) -> bool:
    if hasattr(obj, "spin"):
        val = obj.spin
        if isinstance(val, dict):
            return bool(val.get("bool", False))
        return bool(val)
    tb = getattr(obj, "TB", None)
    if tb is not None and hasattr(tb, "spin"):
        val = tb.spin
        if isinstance(val, dict):
            return bool(val.get("bool", False))
        return bool(val)
    return False


def require_spinless(obj, *, feature: str = "this operation") -> None:
    """Fail fast on spinful models (kept for callers that only handle spinless bases)."""
    if _spin_flag(obj):
        raise GrizzlyMEv2FeatureError(f"{feature}: {SPIN_DEFERRED_MSG}")


def require_no_sarpes(exp, *, feature: str = "this operation") -> None:
    """Fail fast when spin-resolved detection is requested (GrizzlyME v2)."""
    if getattr(exp, "sarpes", None) is not None:
        raise GrizzlyMEv2FeatureError(f"{feature}: {SARPES_DEFERRED_MSG}")
