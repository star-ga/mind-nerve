"""Read-only rollup of the telemetry the hooks already write.

N1, per route id: times ranked in ``top`` (the first k logged), times shown
(those appearances only when ``decision`` is ``routed``), times read
(``skill_read`` lines), and the score spread (count, median, quartiles).
N2 buckets ``top2_ratio`` by ``catalog_size`` on the decision line. A ratio
is never dropped for being high. A line that is not JSON is counted and
named. A route id the table does not contain is ``gone``. Quartiles use the
linear position ``(n - 1) * p``, so one log renders the same bytes every run.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


def _quarters(values: list[float]) -> dict:
    """Count, median, and quartiles. ``values`` is non-empty."""
    xs = sorted(values)
    n = len(xs)

    def at(p: float) -> float:
        if n == 1:
            return round(xs[0], 6)
        pos = (n - 1) * p
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return round(xs[lo] * (1.0 - frac) + xs[hi] * frac, 6)

    return {"count": n, "median": at(0.5), "q1": at(0.25), "q3": at(0.75)}


def _spread(scores: list[float]) -> dict:
    if not scores:
        return {"count": 0, "median": None, "q1": None, "q3": None}
    return _quarters(scores)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _catalog_size(value: object) -> int | None:
    number = _finite(value)
    if number is None or number < 0 or int(number) != number:
        return None
    return int(number)


def load_table(path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(id -> name, unique name -> id)``. A missing table is empty."""
    id_to_name: dict[str, str] = {}
    by_name: dict[str, list[str]] = {}
    if path is None or not path.is_file():
        return id_to_name, {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}, {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        rid, name = obj.get("id"), obj.get("name")
        if not isinstance(rid, str) or not rid or not isinstance(name, str) or not name:
            continue
        id_to_name[rid] = name
        by_name.setdefault(name, []).append(rid)
    unique = {name: ids[0] for name, ids in by_name.items() if len(set(ids)) == 1}
    return id_to_name, unique


def _identity(
    entry: dict, id_to_name: dict[str, str], name_to_id: dict[str, str]
) -> tuple[str, str] | None:
    raw_name = entry.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    raw_id = entry.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        rid = raw_id.strip()
        if rid in id_to_name:
            return rid, id_to_name[rid]
        return "gone", name or rid
    if name and name in name_to_id:
        return name_to_id[name], id_to_name.get(name_to_id[name], name)
    if name:
        return "gone", name
    return None


def _blank(kind: str, message: str) -> dict:
    return {
        "log": kind,
        "message": message,
        "routes": [],
        "top2_ratio": [],
        "unreadable": {"count": 0, "lines": []},
    }


def _fresh(rid: str, name: str) -> dict:
    return {
        "id": rid,
        "name": name,
        "times_ranked": 0,
        "times_shown": 0,
        "times_read": 0,
        "scores": [],
    }


def aggregate(text: str, id_to_name: dict[str, str], name_to_id: dict[str, str]) -> dict:
    rows: dict[tuple[str, str], dict] = {}
    ratios: dict[int, list[float]] = {}
    bad: list[dict] = []

    def row_for(ident: tuple[str, str]) -> dict:
        found = rows.get(ident)
        if found is None:
            found = _fresh(ident[0], ident[1])
            rows[ident] = found
        return found

    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad.append({"line": lineno, "reason": "invalid json"})
            continue
        if not isinstance(obj, dict):
            bad.append({"line": lineno, "reason": "not an object"})
            continue
        event = obj.get("event")
        if event == "skill_read":
            ident = _identity(obj, id_to_name, name_to_id)
            if ident is not None:
                row_for(ident)["times_read"] += 1
            continue
        if event != "route_decision":
            continue
        top = obj.get("top")
        shown = obj.get("decision") == "routed"
        if isinstance(top, list):
            seen: set[tuple[str, str]] = set()
            for entry in top:
                if not isinstance(entry, dict):
                    continue
                ident = _identity(entry, id_to_name, name_to_id)
                if ident is None or ident in seen:
                    continue
                seen.add(ident)
                row = row_for(ident)
                row["times_ranked"] += 1
                if shown:
                    row["times_shown"] += 1
                score = _finite(entry.get("score"))
                if score is not None:
                    row["scores"].append(score)
        # High ratios stay in the bucket. Nothing here applies a gate.
        size = _catalog_size(obj.get("catalog_size"))
        ratio = _finite(obj.get("top2_ratio"))
        if size is not None and ratio is not None:
            ratios.setdefault(size, []).append(ratio)

    routes = []
    for row in rows.values():
        scores = row.pop("scores")
        row["spread"] = _spread(scores)
        routes.append(row)
    routes.sort(key=lambda item: (item["id"], item["name"]))
    top2 = []
    for size in sorted(ratios):
        bucket = _quarters(ratios[size])
        bucket["catalog_size"] = size
        top2.append(bucket)
    return {
        "log": "ok",
        "message": "",
        "routes": routes,
        "top2_ratio": top2,
        "unreadable": {"count": len(bad), "lines": bad},
    }


def build_report(log_path: Path | None, table_path: Path | None) -> dict:
    id_to_name, name_to_id = load_table(table_path)
    if log_path is None or not log_path.is_file():
        return _blank("missing", "telemetry log is missing")
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _blank("missing", "telemetry log is missing")
    if not text.strip():
        return _blank("empty", "telemetry log is empty")
    return aggregate(text, id_to_name, name_to_id)


def _num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def render_json(report: dict) -> str:
    return json.dumps(report, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n"


def render_text(report: dict) -> str:
    if report["log"] in ("missing", "empty"):
        return f"telemetry log is {report['log']}\n"
    lines: list[str] = []
    bad = report["unreadable"]
    if bad["count"]:
        named = ", ".join(f"{item['line']} {item['reason']}" for item in bad["lines"])
        lines.append(f"unreadable: {bad['count']} ({named})")
    for row in report["routes"]:
        spread = row["spread"]
        if spread["count"]:
            scores = (
                f"n={spread['count']} median={_num(spread['median'])} "
                f"q1={_num(spread['q1'])} q3={_num(spread['q3'])}"
            )
        else:
            scores = "n=0"
        lines.append(
            f"{row['id']} {row['name']} ranked={row['times_ranked']} "
            f"shown={row['times_shown']} read={row['times_read']} {scores}"
        )
    for bucket in report["top2_ratio"]:
        lines.append(
            f"top2_ratio catalog_size={bucket['catalog_size']} n={bucket['count']} "
            f"median={_num(bucket['median'])} q1={_num(bucket['q1'])} q3={_num(bucket['q3'])}"
        )
    if not lines:
        lines.append("no route telemetry")
    return "\n".join(lines) + "\n"


def _log_path(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    env = os.environ.get("MIND_NERVE_TELEMETRY", "").strip()
    return Path(env) if env else None


def _table_path(explicit: str | None, runtime_dir: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    if runtime_dir:
        return Path(runtime_dir) / "route_table.jsonl"
    env = os.environ.get("MIND_NERVE_RUNTIME_DIR", "").strip()
    if env:
        return Path(env) / "route_table.jsonl"
    return Path.home() / ".local" / "share" / "mind-nerve" / "runtime" / "route_table.jsonl"


def emit_stats(
    log: str | None, route_table: str | None, runtime_dir: str | None, as_json: bool
) -> int:
    report = build_report(_log_path(log), _table_path(route_table, runtime_dir))
    sys.stdout.write(render_json(report) if as_json else render_text(report))
    return 0
