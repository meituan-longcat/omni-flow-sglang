"""CFG group identity and queue rules, independent of scheduler/KV internals."""

import math
import os


def _incomplete_group_timeout_seconds():
    raw = os.environ.get("SGLANG_INCOMPLETE_GROUP_TIMEOUT_SECONDS", "30")
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise ValueError(
            "SGLANG_INCOMPLETE_GROUP_TIMEOUT_SECONDS must be a number"
        ) from exc
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError(
            "SGLANG_INCOMPLETE_GROUP_TIMEOUT_SECONDS must be finite and >= 0"
        )
    return timeout


INCOMPLETE_GROUP_TIMEOUT_SECONDS = _incomplete_group_timeout_seconds()


def group_specs(extra, session_id=None):
    if extra is None:
        return None, None
    if not isinstance(extra, dict):
        raise ValueError("input_extra_infos must be a dictionary or None")
    name, size, scope = (
        extra.get(key) for key in ("group_name", "group_size", "group_scope")
    )
    if name is None:
        if size is not None or scope is not None:
            raise ValueError("group_size/group_scope requires group_name")
        return None, None
    if not isinstance(name, str) or not name.strip():
        raise ValueError("group_name must be a non-empty string")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("group_size must be a positive integer")
    scope = session_id if scope is None else scope
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError("grouped requests require a session or explicit group_scope")
    return (scope, name), size


def admission_units(reqs):
    """Keep queue order; omit incomplete groups and report malformed groups."""
    groups = {}
    for req in reqs:
        key, _ = req.get_group_specs()
        if key is not None:
            groups.setdefault(key, []).append(req)
    invalid, complete = {}, set()
    for key, members in groups.items():
        sizes = {req.get_group_specs()[1] for req in members}
        if len(sizes) != 1:
            invalid[key] = "inconsistent group_size"
        elif len(members) > next(iter(sizes)):
            invalid[key] = "too many members in request group"
        elif len({req.priority for req in members}) != 1:
            invalid[key] = "inconsistent group priority"
        elif len(members) == next(iter(sizes)):
            complete.add(key)
    units, emitted = [], set()
    for req in reqs:
        key, _ = req.get_group_specs()
        if key is None:
            units.append((req,))
        elif key in complete and key not in emitted:
            units.append(tuple(groups[key]))
            emitted.add(key)
    return units, invalid


def expired_incomplete_groups(reqs, now, timeout=INCOMPLETE_GROUP_TIMEOUT_SECONDS):
    if timeout <= 0:
        return set()
    groups = {}
    for req in reqs:
        key, _ = req.get_group_specs()
        if key is not None:
            groups.setdefault(key, []).append(req)
    expired = set()
    for key, members in groups.items():
        sizes = {req.get_group_specs()[1] for req in members}
        if len(sizes) != 1 or len(members) >= next(iter(sizes)):
            continue
        times = [
            req.time_stats.wait_queue_entry_time
            for req in members
            if req.time_stats.wait_queue_entry_time > 0
        ]
        if times and now - min(times) >= timeout:
            expired.add(key)
    return expired


def propagate_group_finish(reqs):
    """Commit terminal state only after every member consumed this result tick."""
    reasons = {}
    for req in reqs:
        key, _ = req.get_group_specs()
        reason = req.finished_reason or req.to_finish
        if key is not None and reason is not None:
            reasons.setdefault(key, reason)
    for req in reqs:
        key, _ = req.get_group_specs()
        if key in reasons and not req.finished():
            req.finished_reason = req.to_finish or reasons[key]
            req.to_finish = None
            if req.finished_len is None:
                req.finished_len = len(req.output_ids)
            if req.grammar is not None:
                req.grammar.finished = True


def retraction_unit(indices, reqs):
    """Remove the least preferred complete CFG unit from the retained indices."""
    idx = indices.pop()
    key, _ = reqs[idx].get_group_specs()
    unit = [idx]
    if key is not None:
        unit.extend(i for i in indices if reqs[i].get_group_specs()[0] == key)
        removed = set(unit)
        indices[:] = [i for i in indices if i not in removed]
    return unit
