"""Read-only aggregation of the telemetry the hook already writes.

N1 is per route id: times ranked in the first k, times shown, times read,
and the score spread (count, median, quartiles). N2 is the median and
quartiles of ``top2_ratio`` for each catalog size in the log. The report
never gates. These tests build their own logs; they do not import torch.
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest


def _run(argv: list[str]) -> tuple[int, str]:
    from mind_nerve.cli import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
    return code, buf.getvalue()


def _table(path: Path, rows: list[tuple[str, str]]) -> Path:
    lines = [
        json.dumps({"id": rid, "name": name, "kind": "skill"}, separators=(",", ":"))
        for rid, name in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _top(name: str, score: float, kind: str = "skill", rid: str | None = None) -> dict:
    row = {
        "name": name,
        "score": score,
        "kind": kind,
        "path": f"/hub/{name}/SKILL.md",
    }
    if rid is not None:
        row["id"] = rid
    return row


def _decision(
    generation: str,
    decision: str,
    top: list[dict],
    **extra: object,
) -> str:
    record: dict = {
        "v": 1,
        "event": "route_decision",
        "decision": decision,
        "generation": generation,
        "top": top,
    }
    record.update(extra)
    return json.dumps(record, separators=(",", ":"))


def _read(name: str, generation: str) -> str:
    return json.dumps(
        {
            "v": 1,
            "event": "skill_read",
            "name": name,
            "generation": generation,
            "was_projected": True,
            "in_hub": True,
        },
        separators=(",", ":"),
    )


def _stats(log: Path, table: Path, *, as_json: bool = True) -> tuple[int, str]:
    argv = ["stats", "--log", str(log), "--route-table", str(table)]
    if as_json:
        argv.append("--json")
    return _run(argv)


def _body(log: Path, table: Path) -> dict:
    code, out = _stats(log, table)
    assert code == 0
    return json.loads(out)


def test_n1_per_route_counts_and_score_spread(tmp_path: Path) -> None:
    """Three routes, events in mixed order: ranked, shown, read, and quartiles."""
    table = _table(
        tmp_path / "route_table.jsonl",
        [("id-alpha", "alpha"), ("id-beta", "beta"), ("id-gamma", "gamma")],
    )
    # A read of alpha is logged before the decision that ranked it. Order
    # must not change the join.
    log = tmp_path / "telemetry.jsonl"
    log.write_text(
        "\n".join(
            [
                _read("alpha", "g2"),
                _decision("g1", "routed", [_top("alpha", 0.8), _top("beta", 0.4)]),
                _read("beta", "g1"),
                _decision(
                    "g2",
                    "routed",
                    [_top("alpha", 0.6), _top("gamma", 0.2, kind="agent")],
                ),
                _read("alpha", "g1"),
                _decision("g3", "routed", [_top("beta", 0.9)]),
                _decision("g4", "skip", [_top("gamma", 0.1)]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    body = _body(log, table)
    by_name = {row["name"]: row for row in body["routes"]}
    assert set(by_name) == {"alpha", "beta", "gamma"}

    alpha = by_name["alpha"]
    assert alpha["id"] == "id-alpha"
    assert alpha["times_ranked"] == 2
    assert alpha["times_shown"] == 2
    assert alpha["times_read"] == 2
    assert alpha["spread"]["count"] == 2
    assert alpha["spread"]["q1"] == pytest.approx(0.65)
    assert alpha["spread"]["median"] == pytest.approx(0.7)
    assert alpha["spread"]["q3"] == pytest.approx(0.75)

    beta = by_name["beta"]
    assert beta["id"] == "id-beta"
    assert beta["times_ranked"] == 2
    assert beta["times_shown"] == 2
    assert beta["times_read"] == 1
    assert beta["spread"]["count"] == 2
    assert beta["spread"]["q1"] == pytest.approx(0.525)
    assert beta["spread"]["median"] == pytest.approx(0.65)
    assert beta["spread"]["q3"] == pytest.approx(0.775)

    # gamma is ranked on a skip as well as a routed decision, so ranked
    # and shown are not the same counter.
    gamma = by_name["gamma"]
    assert gamma["id"] == "id-gamma"
    assert gamma["times_ranked"] == 2
    assert gamma["times_shown"] == 1
    assert gamma["times_read"] == 0
    assert gamma["spread"]["count"] == 2
    assert gamma["spread"]["q1"] == pytest.approx(0.125)
    assert gamma["spread"]["median"] == pytest.approx(0.15)
    assert gamma["spread"]["q3"] == pytest.approx(0.175)


def test_n2_top2_ratio_by_catalog_size_never_gates(tmp_path: Path) -> None:
    """Two catalog sizes. A ratio of 1.0 stays in the distribution."""
    table = _table(tmp_path / "route_table.jsonl", [("id-alpha", "alpha")])
    log = tmp_path / "telemetry.jsonl"
    log.write_text(
        "\n".join(
            [
                _decision("a", "routed", [_top("alpha", 0.5)], catalog_size=10, top2_ratio=0.2),
                _decision("b", "routed", [_top("alpha", 0.5)], catalog_size=40, top2_ratio=1.0),
                _decision("c", "routed", [_top("alpha", 0.5)], catalog_size=10, top2_ratio=0.5),
                _decision("d", "routed", [_top("alpha", 0.5)], catalog_size=10, top2_ratio=0.8),
                _decision("e", "routed", [_top("alpha", 0.5)], catalog_size=40, top2_ratio=0.1),
                _decision("f", "routed", [_top("alpha", 0.5)], catalog_size=10, top2_ratio=None),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    code, out = _stats(log, table)
    assert code == 0
    body = json.loads(out)
    assert [row["catalog_size"] for row in body["top2_ratio"]] == [10, 40]
    small, large = body["top2_ratio"]
    assert small["count"] == 3
    assert small["q1"] == pytest.approx(0.35)
    assert small["median"] == pytest.approx(0.5)
    assert small["q3"] == pytest.approx(0.65)
    # 1.0 is a near-tie. It is reported, not dropped.
    assert large["count"] == 2
    assert large["q1"] == pytest.approx(0.325)
    assert large["median"] == pytest.approx(0.55)
    assert large["q3"] == pytest.approx(0.775)
    assert "gate" not in out.lower()
    assert "evict" not in out.lower()


def test_unreadable_line_is_counted_and_named(tmp_path: Path) -> None:
    table = _table(tmp_path / "route_table.jsonl", [("id-alpha", "alpha")])
    log = tmp_path / "telemetry.jsonl"
    log.write_text(
        "\n".join(
            [
                _decision("g", "routed", [_top("alpha", 0.5)]),
                "{not json",
                _read("alpha", "g"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    body = _body(log, table)
    assert body["unreadable"]["count"] == 1
    assert body["unreadable"]["lines"] == [{"line": 2, "reason": "invalid json"}]
    alpha = body["routes"][0]
    assert alpha["name"] == "alpha"
    assert alpha["times_ranked"] == 1
    assert alpha["times_read"] == 1


def test_empty_or_missing_log_exits_zero_and_says_so(tmp_path: Path) -> None:
    table = _table(tmp_path / "route_table.jsonl", [("id-alpha", "alpha")])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    code, out = _stats(empty, table)
    assert code == 0
    body = json.loads(out)
    assert body["log"] == "empty"
    assert "empty" in body["message"]
    assert body["routes"] == []

    code, text = _stats(empty, table, as_json=False)
    assert code == 0
    assert "empty" in text

    missing = tmp_path / "no-such.jsonl"
    code, out = _stats(missing, table)
    assert code == 0
    body = json.loads(out)
    assert body["log"] == "missing"
    assert "missing" in body["message"]

    code, text = _stats(missing, table, as_json=False)
    assert code == 0
    assert "missing" in text


def test_two_runs_over_the_same_log_give_the_same_bytes(tmp_path: Path) -> None:
    table = _table(
        tmp_path / "route_table.jsonl",
        [("id-alpha", "alpha"), ("id-beta", "beta")],
    )
    log = tmp_path / "telemetry.jsonl"
    log.write_text(
        "\n".join(
            [
                _read("beta", "g1"),
                _decision(
                    "g1",
                    "routed",
                    [_top("alpha", 0.8), _top("beta", 0.4)],
                    catalog_size=10,
                    top2_ratio=0.5,
                ),
                "not-json",
                _decision(
                    "g2",
                    "routed",
                    [_top("alpha", 0.2)],
                    catalog_size=40,
                    top2_ratio=0.9,
                ),
                _read("alpha", "g2"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    first_json = _stats(log, table)
    second_json = _stats(log, table)
    assert first_json == second_json
    assert first_json[0] == 0
    first_text = _stats(log, table, as_json=False)
    second_text = _stats(log, table, as_json=False)
    assert first_text == second_text
    assert first_text[1] == second_text[1]
    assert first_text[1].endswith("\n")


def test_unknown_route_id_is_gone(tmp_path: Path) -> None:
    table = _table(tmp_path / "route_table.jsonl", [("id-alpha", "alpha")])
    log = tmp_path / "telemetry.jsonl"
    log.write_text(
        _decision(
            "g",
            "routed",
            [_top("alpha", 0.9), _top("ghost", 0.4, rid="deadbeef")],
        )
        + "\n",
        encoding="utf-8",
    )
    body = _body(log, table)
    by_name = {row["name"]: row for row in body["routes"]}
    assert by_name["alpha"]["id"] == "id-alpha"
    assert by_name["ghost"]["id"] == "gone"
    assert by_name["ghost"]["times_ranked"] == 1
    assert by_name["ghost"]["times_shown"] == 1
