"""Read-only aggregation of the telemetry the hook already writes.

N1 is per route id: times ranked in the first k, times shown, times read,
and the score spread (count, median, quartiles). N2 is the median and
quartiles of ``top2_ratio``. The hook records ``generation`` and
``top2_ratio`` and does not record ``catalog_size``; the tests that cover
that shape call the hook and the observe script. The report never gates.
These tests do not import torch.
"""

from __future__ import annotations

import io
import json
import os
import runpy
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

_HOOK = Path(__file__).resolve().parents[2] / "integrations" / "hook" / "mind-nerve-hook"
_OBSERVE = Path(__file__).resolve().parents[2] / "integrations" / "hook" / "mind-nerve-observe"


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


def _hub_skill(hub: Path, name: str) -> Path:
    skill = hub / name
    skill.mkdir(parents=True, exist_ok=True)
    md = skill / "SKILL.md"
    md.write_text(
        f"---\nname: {name}\ndescription: {name} skill\n---\n\n# {name}\n",
        encoding="utf-8",
    )
    return md


def _load_hook(monkeypatch: pytest.MonkeyPatch, tmp: Path, telemetry: Path) -> dict:
    """Exec the hook the way a CLI would, with telemetry pointed at ``tmp``."""
    monkeypatch.setenv("MIND_NERVE_ENV_FILE", str(tmp / "no-such-env"))
    monkeypatch.setenv("MIND_NERVE_TELEMETRY", str(telemetry))
    monkeypatch.setenv("MIND_NERVE_LOG", "")
    monkeypatch.setenv("MIND_NERVE_SOURCE_DIR", str(tmp / "hub"))
    monkeypatch.setenv("MIND_NERVE_PROJECTED_DIR", str(tmp / "projected"))
    monkeypatch.setenv("MIND_NERVE_STATE_DIR", str(tmp / "state"))
    monkeypatch.setenv("MIND_NERVE_AGENT_DIRS", str(tmp / "agents"))
    ns = runpy.run_path(str(_HOOK), run_name="hook_stats_writer")
    # runpy returns a shallow copy of the module dict. Patch the dict the
    # functions actually close over, or main() keeps the real query_daemon.
    ns["main"].__globals__["query_daemon"] = ns["query_daemon"]
    return ns


def _drive_hook(ns: dict, prompt: str, routes: list[dict]) -> None:
    globals_ = ns["main"].__globals__
    globals_["query_daemon"] = lambda _prompt, _k, routes=routes: routes
    old = sys.stdin
    sys.stdin = io.StringIO(
        json.dumps({"hookEventName": "UserPromptSubmit", "prompt": prompt})
    )
    try:
        with redirect_stdout(io.StringIO()):
            ns["main"]()
    finally:
        sys.stdin = old


def _daemon_route(name: str, score: float, md: Path) -> dict:
    return {
        "name": name,
        "score": score,
        "kind": "skill",
        "source_path": str(md),
        "source_repo": "local",
    }


def _observe_read(telemetry: Path, projected: Path, source: Path, skill_md: Path) -> None:
    env = os.environ.copy()
    env["MIND_NERVE_TELEMETRY"] = str(telemetry)
    env["MIND_NERVE_PROJECTED_DIR"] = str(projected)
    env["MIND_NERVE_SOURCE_DIR"] = str(source)
    env["MIND_NERVE_ENV_FILE"] = str(telemetry.parent / "no-such-env")
    payload = json.dumps(
        {"tool_name": "Read", "tool_input": {"file_path": str(skill_md)}}
    )
    subprocess.run(
        [sys.executable, str(_OBSERVE)],
        input=payload,
        text=True,
        env=env,
        check=True,
        capture_output=True,
    )


def _finite_ratio(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def test_n2_real_hook_events_bucket_by_generation_and_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Events the hook writes have no catalog_size. Bucket by generation.

    When manifest.json beside the route table names the same generation,
    the size is the number of rows. Every finite top2_ratio is in a bucket
    or in the rest named ``no generation``, and the report prints that check.
    A ratio of 1.0 stays in the distribution.
    """
    hub = tmp_path / "hub"
    mds = {name: _hub_skill(hub, name) for name in ("alpha", "beta", "gamma", "delta")}
    log = tmp_path / "telemetry.jsonl"
    ns = _load_hook(monkeypatch, tmp_path, log)
    _drive_hook(
        ns,
        "deploy the worker service",
        [_daemon_route("alpha", 0.8, mds["alpha"]), _daemon_route("beta", 0.4, mds["beta"])],
    )
    _drive_hook(
        ns,
        "refactor the worker service",
        [_daemon_route("alpha", 0.8, mds["alpha"]), _daemon_route("beta", 0.6, mds["beta"])],
    )
    _drive_hook(
        ns,
        "ship the release candidate",
        [_daemon_route("gamma", 0.5, mds["gamma"]), _daemon_route("delta", 0.5, mds["delta"])],
    )
    _drive_hook(
        ns,
        "trace the failing test",
        [_daemon_route("alpha", 0.9, mds["alpha"])],
    )
    written = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for record in written:
        assert record["event"] == "route_decision"
        assert "catalog_size" not in record
        assert "generation" in record
        assert "top2_ratio" in record
    finite = [record for record in written if _finite_ratio(record.get("top2_ratio")) is not None]
    assert len(finite) == 3
    assert any(record.get("top2_ratio") is None for record in written)
    generations = {record["generation"] for record in finite}
    assert len(generations) == 2
    tied = next(record for record in finite if record["top2_ratio"] == 1.0)
    matched = next(record for record in finite if record["top2_ratio"] != 1.0)
    # A finite ratio with no generation is the named rest. The writer appends
    # it; the hook's main() always sets generation, so this line is the edge.
    ns["main"].__globals__["telemetry"](
        {
            "event": "route_decision",
            "decision": "routed",
            "reason": "ok",
            "query_sha": "abcd",
            "query_len": 4,
            "evaluated_len": 4,
            "cli_event": "UserPromptSubmit",
            "min_score": ns["main"].__globals__["MIN_SCORE"],
            "top2_ratio": 0.25,
            "raw": 2,
            "deduped": 2,
            "thresholded": 2,
            "kept": 2,
            "projected": 0,
            "top": [],
            "ms": 0,
        }
    )

    table = _table(
        tmp_path / "route_table.jsonl",
        [("r1", "alpha"), ("r2", "beta"), ("r3", "gamma"), ("r4", "delta")],
    )
    # catalog_version is a different string. Only `generation` may supply the size.
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"generation": matched["generation"], "catalog_version": "v1.1-oss"}
        ),
        encoding="utf-8",
    )

    code, out = _stats(log, table)
    assert code == 0
    body = json.loads(out)
    assert "gate" not in out.lower()
    assert "evict" not in out.lower()
    size_buckets = [row for row in body["top2_ratio"] if row.get("note") is None]
    gen_buckets = [row for row in body["top2_ratio"] if row.get("note") is not None]
    assert [row["catalog_size"] for row in size_buckets] == [4]
    assert size_buckets[0]["count"] == 2
    assert size_buckets[0]["q1"] == pytest.approx(0.5625)
    assert size_buckets[0]["median"] == pytest.approx(0.625)
    assert size_buckets[0]["q3"] == pytest.approx(0.6875)
    assert len(gen_buckets) == 1
    assert gen_buckets[0]["generation"] == tied["generation"]
    assert gen_buckets[0]["note"] == "catalog size not recorded"
    assert gen_buckets[0]["count"] == 1
    assert gen_buckets[0]["median"] == pytest.approx(1.0)
    check = body["top2_ratio_check"]
    assert check["rest"]["name"] == "no generation"
    assert check["rest"]["count"] == 1
    assert check["buckets"] == 3
    assert check["events"] == 4
    assert check["buckets"] + check["rest"]["count"] == check["events"]

    code, text = _stats(log, table, as_json=False)
    assert code == 0
    assert "catalog size not recorded" in text
    assert f"generation={tied['generation']}" in text
    assert "catalog_size=4" in text
    assert "top2_ratio check buckets=3 rest no generation=1 events=4" in text
    assert "1.0" in text or "1" in text


def test_missing_log_names_variable_option_and_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Unset MIND_NERVE_TELEMETRY must say how to name the file.

    integrations/README.md documents no default path for the variable, so
    the text names the variable and the ``--log`` option and says the log
    is opt-in.
    """
    monkeypatch.delenv("MIND_NERVE_TELEMETRY", raising=False)
    table = _table(tmp_path / "route_table.jsonl", [("id-alpha", "alpha")])
    code, text = _run(["stats", "--route-table", str(table)])
    assert code == 0
    assert "missing" in text
    assert "opt-in" in text
    assert "MIND_NERVE_TELEMETRY" in text
    assert "--log" in text
    assert "telemetry.jsonl" not in text

    code, out = _run(["stats", "--route-table", str(table), "--json"])
    assert code == 0
    body = json.loads(out)
    assert body["log"] == "missing"
    message = body["message"]
    assert "missing" in message
    assert "opt-in" in message
    assert "MIND_NERVE_TELEMETRY" in message
    assert "--log" in message
    assert "telemetry.jsonl" not in message


def test_share_line_above_the_route_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One line above the route list: routed, shown, reads, was_projected."""
    hub = tmp_path / "hub"
    mds = {name: _hub_skill(hub, name) for name in ("alpha", "beta", "gamma")}
    log = tmp_path / "telemetry.jsonl"
    ns = _load_hook(monkeypatch, tmp_path, log)
    _drive_hook(
        ns,
        "deploy the worker service",
        [_daemon_route("alpha", 0.8, mds["alpha"]), _daemon_route("beta", 0.4, mds["beta"])],
    )
    _drive_hook(
        ns,
        "trace the failing test",
        [_daemon_route("gamma", 0.9, mds["gamma"])],
    )
    live = tmp_path / "live-gen"
    (live / "alpha").mkdir(parents=True)
    projected = tmp_path / "observe-projected"
    projected.symlink_to(live)
    _observe_read(log, projected, hub, mds["alpha"])
    _observe_read(log, projected, hub, mds["gamma"])

    table = _table(
        tmp_path / "route_table.jsonl",
        [("id-alpha", "alpha"), ("id-beta", "beta"), ("id-gamma", "gamma")],
    )
    code, text = _stats(log, table, as_json=False)
    assert code == 0
    lines = text.splitlines()
    share_at = [i for i, line in enumerate(lines) if line.startswith("share ")]
    route_at = [i for i, line in enumerate(lines) if " ranked=" in line]
    assert share_at == [route_at[0] - 1]
    assert lines[share_at[0]] == "share routed=2 shown=3 reads=2 was_projected=1"

    code, out = _stats(log, table)
    assert code == 0
    body = json.loads(out)
    assert body["share"] == {
        "routed": 2,
        "shown": 3,
        "reads": 2,
        "was_projected": 1,
    }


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
