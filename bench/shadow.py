"""Shadow logging for cache-dit's batch-level skip decision (arm D).

`CachedContextManager.similarity(t1, t2, *, threshold, parallelized, prefix)`
(.ref/cache_dit/caching/cache_contexts/cache_manager.py) reduces the FULL
batched tensor to one scalar diff and makes one skip/compute decision for the
whole batch. This module wraps that method on the manager instance to also
record, per sample row i, diff_i and (diff_i < threshold) next to the batch
decision -- without changing what the library returns or how it behaves.

The wrapper is deliberately torch-free: it only uses tensor methods
(.detach/.abs/.mean/.shape/.dim/.tolist) so it can be unit-tested on CPU with
tiny fake tensors and fake managers.

Per-row math mirrors the library's default path (important_condition_threshold
= 0, not parallelized, no separate-CFG reuse):

    batch:  diff   = mean(|t1 - t2|) / mean(|t1|)          (over all elements)
    row i:  diff_i = mean(|t1_i - t2_i|) / mean(|t1_i|)    (over row i only)

Note the batch diff is a ratio of means, NOT the mean of per-row ratios --
that discrepancy is exactly what this shadow logging measures.

Zero-denominator guard: if mean(|t1_i|) == 0 the ratio is
non-finite (inf, or NaN when the numerator is also 0). The library's own
comparison `diff < threshold` is False for non-finite diffs, so records store
diff=None and below=False for them -- faithful to the library's decision and
safe for JSON.
"""

import math


def _call0(manager, name, default):
    """Call a no-arg getter on the manager if present; else return default.

    Read-only introspection only; any failure falls back to `default` so the
    wrapper can never break the library's control flow.
    """
    fn = getattr(manager, name, None)
    if fn is None:
        return default
    try:
        return fn()
    except Exception:
        return default


def is_eligible(manager, t1, t2, threshold):
    """Mirror the early-out paths of CachedContextManager.similarity.

    Returns True only when the library would take the "compute the diff"
    branch, i.e. the decision this call actually made. Special cases
    (threshold <= 0, threshold >= 1, shape mismatch, separate-CFG diff reuse)
    are not recorded.
    """
    if not (0.0 < threshold < 1.0):
        return False
    if tuple(t1.shape) != tuple(t2.shape):
        return False
    # Separate-CFG reuse path: the diff is copied from the non-CFG step, so
    # no fresh per-row diff exists for this call.
    if (_call0(manager, "enable_separate_cfg", False)
            and _call0(manager, "is_separate_cfg_step", False)
            and not _call0(manager, "cfg_diff_compute_separate", True)
            and _call0(manager, "get_current_step_residual_diff", None) is not None):
        return False
    return True


def per_row_diffs(t1, t2):
    """Return [diff_i] for each batch row, mirroring the library's diff math.

    Rows are dim 0; all remaining dims are reduced. A tensor with no batch
    dim (dim < 2) is treated as a single row.
    """
    t1 = t1.detach() if hasattr(t1, "detach") else t1
    t2 = t2.detach() if hasattr(t2, "detach") else t2
    if t1.dim() > 1:
        dims = tuple(range(1, t1.dim()))
        num = (t1 - t2).abs().mean(dim=dims)
        den = t1.abs().mean(dim=dims)
        diffs = (num / den).tolist()
        if not isinstance(diffs, list):
            diffs = [diffs]
        return [float(d) for d in diffs]
    num = (t1 - t2).abs().mean()
    den = t1.abs().mean()
    return [float((num / den).tolist())]


def _finite_or_none(value):
    """None when value is not a finite float (zero-denominator guard)."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def make_record(manager, t1, t2, threshold, prefix, batch_decision):
    """Build one shadow record for an eligible similarity() call."""
    diffs = per_row_diffs(t1, t2)
    rows = []
    for i, d in enumerate(diffs):
        finite = _finite_or_none(d)
        rows.append({
            "row": i,
            "diff": finite,
            # The library's `diff < threshold` is False for non-finite diffs.
            "below": bool(finite is not None and finite < threshold),
        })
    return {
        "step": _call0(manager, "get_current_step", None),
        "prefix": prefix,
        "threshold": float(threshold),
        # The batch-level diff the library itself recorded for this step
        # (read back after the original call ran); None when non-finite.
        "batch_diff": _finite_or_none(
            _call0(manager, "get_current_step_residual_diff", None)),
        "batch_decision": bool(batch_decision),
        "rows": rows,
    }


class SimilarityShadow:
    """Instance-level wrapper around manager.similarity.

    Usage:
        shadow = SimilarityShadow(manager, threshold).install()
        ... run the pipeline call ...
        records = shadow.records
        shadow.uninstall()

    The wrapped call returns exactly what the original similarity() returned;
    the wrapper only appends to `records` on eligible calls.
    """

    def __init__(self, manager, threshold, records=None):
        self.manager = manager
        self.threshold = float(threshold)
        self.records = records if records is not None else []
        self._original = None
        self._had_instance_attr = False

    def install(self):
        if self._original is not None:
            raise RuntimeError("SimilarityShadow is already installed")
        self._had_instance_attr = "similarity" in vars(self.manager)
        self._original = self.manager.similarity  # bound method
        original = self._original
        shadow = self

        def wrapped(t1, t2, *, threshold, parallelized=False, prefix="Fn"):
            eligible = is_eligible(shadow.manager, t1, t2, threshold)
            # Delegate first: the library's return value and side effects
            # (residual-diff bookkeeping) are completely untouched.
            result = original(t1, t2, threshold=threshold,
                              parallelized=parallelized, prefix=prefix)
            if eligible:
                shadow.records.append(
                    make_record(shadow.manager, t1, t2, threshold, prefix, result))
            return result

        self.manager.similarity = wrapped
        return self

    def uninstall(self):
        if self._original is None:
            return
        if self._had_instance_attr:
            self.manager.similarity = self._original
        else:
            try:
                del self.manager.similarity
            except AttributeError:
                pass
        self._original = None


def rows_for_sample(records, row_index):
    """Extract one sample's row from a call's shadow records.

    Returns a list of per-decision dicts: {step, prefix, diff_i, below_i,
    batch_decision, batch_diff}. Rows missing from a record (e.g. batch size
    changed mid-call) are skipped.
    """
    out = []
    for rec in records:
        for row in rec.get("rows", []):
            if row.get("row") == row_index:
                out.append({
                    "step": rec.get("step"),
                    "prefix": rec.get("prefix"),
                    "diff_i": row.get("diff"),
                    "below_i": row.get("below"),
                    "batch_decision": rec.get("batch_decision"),
                    "batch_diff": rec.get("batch_diff"),
                })
                break
    return out
