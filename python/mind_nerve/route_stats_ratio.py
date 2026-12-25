"""Bucket ``top2_ratio`` for ``mind-nerve stats``.

A finite ratio with ``catalog_size`` is bucketed by that size. The hook
does not record a size. The bucket is then the decision's ``generation``,
and the note is ``catalog size not recorded``. When the route table's
generation is that same string, the size is the table's row count. A
finite ratio with neither a size nor a generation is the rest named
``no generation``. The check is buckets + rest = events.
"""

from __future__ import annotations

import math
from pathlib import Path

# integrations/README.md lists hook variables. MIND_NERVE_LOG has a default
# path there. MIND_NERVE_TELEMETRY does not, so a missing log names the
# variable and the --log option and does not invent a path.
_README = Path(__file__).resolve().parents[2] / "integrations" / "README.md"


def documented_telemetry_default() -> str | None:
    try:
        lines = _README.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if "MIND_NERVE_TELEMETRY" not in line or not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if not cells or cells[0] != "MIND_NERVE_TELEMETRY":
            continue
        default = cells[1] if len(cells) > 1 else ""
        if default.startswith(("~", "/")):
            return default
        return None
    return None


def missing_message() -> str:
    text = (
        "telemetry log is missing; the log is opt-in; "
        "name the file with MIND_NERVE_TELEMETRY or --log"
    )
    documented = documented_telemetry_default()
    if documented:
        return f"{text}; documented place {documented}"
    return text


def finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def catalog_size(value: object) -> int | None:
    number = finite(value)
    if number is None or number < 0 or int(number) != number:
        return None
    return int(number)


def quarters(values: list[float]) -> dict:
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


def spread(scores: list[float]) -> dict:
    if not scores:
        return {"count": 0, "median": None, "q1": None, "q3": None}
    return quarters(scores)


def num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def take_ratio(
    obj: dict,
    by_size: dict[int, list[float]],
    by_gen: dict[str, list[float]],
    *,
    table_generation: str | None,
    table_rows: int,
) -> str | None:
    """Fold one object. ``bucket`` or ``rest`` when it has a finite ratio."""
    if obj.get("event") != "route_decision" or "top2_ratio" not in obj:
        return None
    ratio = finite(obj.get("top2_ratio"))
    if ratio is None:
        return None
    size = catalog_size(obj.get("catalog_size"))
    raw = obj.get("generation")
    gen = raw.strip() if isinstance(raw, str) else ""
    if size is None and gen and table_generation and gen == table_generation:
        size = table_rows
    if size is not None:
        by_size.setdefault(size, []).append(ratio)
        return "bucket"
    if gen:
        by_gen.setdefault(gen, []).append(ratio)
        return "bucket"
    return "rest"


def ratio_sections(
    by_size: dict[int, list[float]],
    by_gen: dict[str, list[float]],
    rest_count: int,
) -> tuple[list[dict], dict]:
    top2: list[dict] = []
    for size in sorted(by_size):
        bucket = quarters(by_size[size])
        bucket["catalog_size"] = size
        top2.append(bucket)
    for gen in sorted(by_gen):
        bucket = quarters(by_gen[gen])
        bucket["generation"] = gen
        bucket["catalog_size"] = None
        bucket["note"] = "catalog size not recorded"
        top2.append(bucket)
    buckets = sum(row["count"] for row in top2)
    check = {
        "events": buckets + rest_count,
        "buckets": buckets,
        "rest": {"name": "no generation", "count": rest_count},
    }
    return top2, check


def ratio_lines(top2: list[dict], check: dict) -> list[str]:
    lines: list[str] = []
    for bucket in top2:
        if bucket.get("note"):
            where = f"generation={bucket['generation']} {bucket['note']}"
        else:
            where = f"catalog_size={bucket['catalog_size']}"
        lines.append(
            f"top2_ratio {where} n={bucket['count']} "
            f"median={num(bucket['median'])} q1={num(bucket['q1'])} q3={num(bucket['q3'])}"
        )
    rest = check["rest"]
    lines.append(
        f"top2_ratio check buckets={check['buckets']} "
        f"rest {rest['name']}={rest['count']} events={check['events']}"
    )
    return lines
