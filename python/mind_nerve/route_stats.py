"""Read-only rollup of the telemetry the hooks already write.

N1, per route id: times ranked in ``top`` (the first k logged), times shown
(those appearances only when ``decision`` is ``routed``), times read
(``skill_read`` lines), and the score spread (count, median, quartiles).
One share line totals decisions routed, routes shown, reads, and reads
whose ``was_projected`` field is true.

N2 buckets a finite ``top2_ratio``. The hook does not record
``catalog_size``; the bucket is the decision's ``generation`` and the line
says the catalog size was not recorded. When the route table in use has
that same generation, the size is the table's row count. The report prints
a check: bucket counts plus the rest named ``no generation`` equal the
number of decisions with a finite ``top2_ratio``. A ratio is never dropped
for being high. A line that is not JSON is counted and named. A route id
the table does not contain is ``gone``. Quartiles use the linear position
``(n - 1) * p``, so one log renders the same bytes every run.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .route_stats_ratio import finite, missing_message, num, ratio_lines
from .route_stats_ratio import ratio_sections, spread, take_ratio


def _table_generation(path: Path, stamped: list[str]) -> str | None:
    """``manifest.json`` beside the table wins; else one agreed row generation."""
    manifest = path.parent / "manifest.json"
    try:
        obj = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        obj = None
    if isinstance(obj, dict):
        gen = obj.get("generation")
        if isinstance(gen, str) and gen.strip():
            return gen.strip()
    if stamped and len(set(stamped)) == 1:
        return stamped[0]
    return None


def load_table(path: Path | None) -> tuple[dict[str, str], dict[str, str], str | None, int]:
    """Return ``(id -> name, unique name -> id, generation, row count)``."""
    id_to_name: dict[str, str] = {}
    by_name: dict[str, list[str]] = {}
    stamped: list[str] = []
    rows = 0
    if path is None or not path.is_file():
        return id_to_name, {}, None, 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}, {}, None, 0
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
        rows += 1
        id_to_name[rid] = name
        by_name.setdefault(name, []).append(rid)
        gen = obj.get("generation")
        if isinstance(gen, str) and gen.strip():
            stamped.append(gen.strip())
    unique = {name: ids[0] for name, ids in by_name.items() if len(set(ids)) == 1}
    return id_to_name, unique, _table_generation(path, stamped), rows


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


def _fresh_share() -> dict:
    return {"routed": 0, "shown": 0, "reads": 0, "was_projected": 0}


def aggregate(
    text: str,
    id_to_name: dict[str, str],
    name_to_id: dict[str, str],
    table_generation: str | None = None,
    table_rows: int = 0,
) -> dict:
    rows: dict[tuple[str, str], dict] = {}
    by_size: dict[int, list[float]] = {}
    by_gen: dict[str, list[float]] = {}
    rest = 0
    share = _fresh_share()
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
            share["reads"] += 1
            if obj.get("was_projected") is True:
                share["was_projected"] += 1
            ident = _identity(obj, id_to_name, name_to_id)
            if ident is not None:
                row_for(ident)["times_read"] += 1
            continue
        if event == "route_decision":
            shown = obj.get("decision") == "routed"
            if shown:
                share["routed"] += 1
            top = obj.get("top")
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
                        share["shown"] += 1
                    score = finite(entry.get("score"))
                    if score is not None:
                        row["scores"].append(score)
            if take_ratio(
                obj,
                by_size,
                by_gen,
                table_generation=table_generation,
                table_rows=table_rows,
            ) == "rest":
                rest += 1

    routes = []
    for row in rows.values():
        scores = row.pop("scores")
        row["spread"] = spread(scores)
        routes.append(row)
    routes.sort(key=lambda item: (item["id"], item["name"]))
    top2, check = ratio_sections(by_size, by_gen, rest)
    return {
        "log": "ok",
        "message": "",
        "share": share,
        "routes": routes,
        "top2_ratio": top2,
        "top2_ratio_check": check,
        "unreadable": {"count": len(bad), "lines": bad},
    }


def build_report(log_path: Path | None, table_path: Path | None) -> dict:
    id_to_name, name_to_id, table_generation, table_rows = load_table(table_path)
    if log_path is None or not log_path.is_file():
        return _blank("missing", missing_message())
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _blank("missing", missing_message())
    if not text.strip():
        return _blank("empty", "telemetry log is empty")
    return aggregate(text, id_to_name, name_to_id, table_generation, table_rows)


def render_json(report: dict) -> str:
    return json.dumps(report, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n"


def _share_line(share: dict) -> str:
    return (
        f"share routed={share['routed']} shown={share['shown']} "
        f"reads={share['reads']} was_projected={share['was_projected']}"
    )


def render_text(report: dict) -> str:
    if report["log"] == "missing":
        return report["message"].rstrip() + "\n"
    if report["log"] == "empty":
        return "telemetry log is empty\n"
    lines: list[str] = []
    bad = report["unreadable"]
    if bad["count"]:
        named = ", ".join(f"{item['line']} {item['reason']}" for item in bad["lines"])
        lines.append(f"unreadable: {bad['count']} ({named})")
    lines.append(_share_line(report["share"]))
    for row in report["routes"]:
        row_spread = row["spread"]
        if row_spread["count"]:
            scores = (
                f"n={row_spread['count']} median={num(row_spread['median'])} "
                f"q1={num(row_spread['q1'])} q3={num(row_spread['q3'])}"
            )
        else:
            scores = "n=0"
        lines.append(
            f"{row['id']} {row['name']} ranked={row['times_ranked']} "
            f"shown={row['times_shown']} read={row['times_read']} {scores}"
        )
    if not report["routes"] and not report["top2_ratio"] and not bad["count"]:
        lines.append("no route telemetry")
    lines.extend(ratio_lines(report["top2_ratio"], report["top2_ratio_check"]))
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
