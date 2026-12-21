"""End-to-end CLI tests (offline, FakeExtractors): run -> report -> calibrate -> review."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from quorum_extract.cli import app

runner = CliRunner()


PROJECT_SRC = """
from pydantic import BaseModel
from quorum_extract import ProjectConfig, QuorumConfig, FakeExtractor

class Invoice(BaseModel):
    vendor: str
    total: float
    currency: str

def load_docs(path):
    # Two docs: d1 has a contested currency, d2 is unanimous.
    yield ("d1", {"id": "d1"})
    yield ("d2", {"id": "d2"})

cheap_a = FakeExtractor("cheap-a", outputs={
    "d1": {"vendor": "ACME", "total": "100.0", "currency": "USD"},
    "d2": {"vendor": "Globex", "total": 50, "currency": "EUR"},
}, cost_usd=0.001, tier=0)
cheap_b = FakeExtractor("cheap-b", outputs={
    "d1": {"vendor": "acme", "total": 100, "currency": "EUR"},
    "d2": {"vendor": "globex", "total": 50.0, "currency": "EUR"},
}, cost_usd=0.001, tier=0)
cheap_c = FakeExtractor("cheap-c", outputs={
    "d1": {"vendor": " ACME ", "total": 100.0, "currency": "GBP"},
    "d2": {"vendor": "Globex", "total": 50, "currency": "EUR"},
}, cost_usd=0.001, tier=0)
strong = FakeExtractor("strong", outputs={
    "d1": {"vendor": "ACME", "total": 100, "currency": "USD"},
    "d2": {"vendor": "Globex", "total": 50, "currency": "EUR"},
}, cost_usd=0.05, tier=1)

config = ProjectConfig(
    schema=Invoice,
    extractors=[cheap_a.to_spec(), cheap_b.to_spec(), cheap_c.to_spec()],
    strong_extractor=strong.to_spec(),
    quorum=QuorumConfig(min_agreement=0.66, escalate_tier=1, escalation_merge="strong_wins"),
    load_docs=load_docs,
)
"""


def write_project(tmp_path) -> str:  # type: ignore[no-untyped-def]
    p = tmp_path / "project.py"
    p.write_text(PROJECT_SRC, encoding="utf-8")
    return str(p)


def test_run_json_and_report(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    docs = tmp_path  # load_docs ignores the path content here
    out = tmp_path / "results.jsonl"

    result = runner.invoke(
        app, ["run", str(docs), "--config", project, "--out", str(out), "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "records" in payload
    assert "budget" in payload
    assert len(payload["records"]) == 2

    # d1 currency was contested -> escalated; vendor/total unanimous -> accepted.
    recs = {r["doc_id"]: r for r in payload["records"]}
    assert recs["d1"]["fields"]["vendor"]["status"] == "accepted"
    assert recs["d1"]["fields"]["currency"]["status"] == "escalated_model"
    # budget: one strong call on d1 only, saving one strong call vs all-frontier.
    assert payload["budget"]["docs_escalated"] == 1
    assert payload["budget"]["saved_usd"] > 0

    # results file persisted; report renders it.
    assert out.exists()
    rep = runner.invoke(app, ["report", str(out), "--format", "md"])
    assert rep.exit_code == 0
    assert "# Quorum extraction report" in rep.output
    assert "Diagnostics" in rep.output


def test_diagnose_csv_md_json_and_bad_format(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    out = tmp_path / "results.jsonl"
    run_res = runner.invoke(
        app, ["run", str(tmp_path), "--config", project, "--out", str(out), "--format", "json"]
    )
    assert run_res.exit_code == 0, run_res.output

    csv_res = runner.invoke(app, ["diagnose", str(out)])  # default --format csv
    assert csv_res.exit_code == 0, csv_res.output
    assert "path,contention_rate,mean_agreement" in csv_res.output
    assert "currency" in csv_res.output

    md_res = runner.invoke(app, ["diagnose", str(out), "--format", "md", "--threshold", "0.4"])
    assert md_res.exit_code == 0
    assert "# Per-field reliability dashboard" in md_res.output

    json_res = runner.invoke(app, ["diagnose", str(out), "--format", "json"])
    assert json_res.exit_code == 0
    payload = json.loads(json_res.output)
    assert "fields" in payload and "systematically_contested" in payload

    bad = runner.invoke(app, ["diagnose", str(out), "--format", "bogus"])
    assert bad.exit_code == 2


def test_diagnose_empty_results_header_only(tmp_path) -> None:  # type: ignore[no-untyped-def]
    empty = tmp_path / "results.jsonl"
    empty.write_text("", encoding="utf-8")
    res = runner.invoke(app, ["diagnose", str(empty)])
    assert res.exit_code == 0
    assert res.output.startswith("path,contention_rate")


def test_suggest_labels_emits_ranked_jsonl(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    out = tmp_path / "results.jsonl"
    run_res = runner.invoke(
        app, ["run", str(tmp_path), "--config", project, "--out", str(out), "--format", "json"]
    )
    assert run_res.exit_code == 0, run_res.output

    res = runner.invoke(app, ["suggest-labels", str(out), "--n", "3"])
    assert res.exit_code == 0, res.output
    lines = [json.loads(line) for line in res.output.splitlines() if line.strip()]
    assert 1 <= len(lines) <= 3
    for row in lines:
        assert set(row) == {"doc_id", "path", "agreement"}
    # Output is deterministic across identical invocations.
    res2 = runner.invoke(app, ["suggest-labels", str(out), "--n", "3"])
    assert res2.output == res.output


def test_run_term_format(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    result = runner.invoke(app, ["run", str(tmp_path), "--config", project])
    assert result.exit_code == 0
    assert "saved" in result.output.lower()


def test_run_with_concurrency_flag_matches_sequential(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    docs = tmp_path

    seq = runner.invoke(
        app, ["run", str(docs), "--config", project, "--format", "json", "--concurrency", "1"]
    )
    par = runner.invoke(
        app, ["run", str(docs), "--config", project, "--format", "json", "--concurrency", "4"]
    )
    assert seq.exit_code == 0, seq.output
    assert par.exit_code == 0, par.output
    assert json.loads(seq.output) == json.loads(par.output)


def test_run_rejects_concurrency_below_one(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    result = runner.invoke(app, ["run", str(tmp_path), "--config", project, "--concurrency", "0"])
    assert result.exit_code == 2
    assert "concurrency" in result.output.lower()


def test_run_with_doc_concurrency_flag_matches_sequential(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    docs = tmp_path

    seq = runner.invoke(
        app, ["run", str(docs), "--config", project, "--format", "json", "--doc-concurrency", "1"]
    )
    par = runner.invoke(
        app, ["run", str(docs), "--config", project, "--format", "json", "--doc-concurrency", "4"]
    )
    assert seq.exit_code == 0, seq.output
    assert par.exit_code == 0, par.output
    seq_payload = json.loads(seq.output)
    par_payload = json.loads(par.output)
    assert par_payload == seq_payload
    assert [r["doc_id"] for r in par_payload["records"]] == ["d1", "d2"]


def test_run_rejects_doc_concurrency_below_one(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    result = runner.invoke(
        app, ["run", str(tmp_path), "--config", project, "--doc-concurrency", "0"]
    )
    assert result.exit_code == 2
    assert "doc-concurrency" in result.output.lower()


def test_run_queue_and_review_and_override(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # Force a needs_review by disabling escalation so contested -> needs_review.
    src = PROJECT_SRC.replace(
        'QuorumConfig(min_agreement=0.66, escalate_tier=1, escalation_merge="strong_wins")',
        "QuorumConfig(min_agreement=0.66)",
    )
    project = tmp_path / "project.py"
    project.write_text(src, encoding="utf-8")
    out = tmp_path / "results.jsonl"
    queue = tmp_path / "queue.jsonl"
    overrides = tmp_path / "overrides.jsonl"

    run_res = runner.invoke(
        app,
        [
            "run",
            str(tmp_path),
            "--config",
            str(project),
            "--out",
            str(out),
            "--queue",
            str(queue),
            "--format",
            "json",
        ],
    )
    assert run_res.exit_code == 0
    assert queue.exists()

    # `review --list` lists pending items non-interactively.
    rev = runner.invoke(app, ["review", str(queue), "--list", "--overrides", str(overrides)])
    assert rev.exit_code == 0
    assert "currency" in rev.output

    # Simulate a human resolution by writing an override, then report merges it.
    overrides.write_text(
        json.dumps({"doc_id": "d1", "path": "currency", "value": "USD"}) + "\n",
        encoding="utf-8",
    )
    rep = runner.invoke(
        app, ["report", str(out), "--overrides", str(overrides), "--format", "json"]
    )
    assert rep.exit_code == 0
    payload = json.loads(rep.output)
    recs = {r["doc_id"]: r for r in payload["records"]}
    assert recs["d1"]["fields"]["currency"]["status"] == "resolved"
    assert recs["d1"]["fields"]["currency"]["value"] == "USD"


def test_review_resolve_single(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"  # need not exist for --resolve
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app,
        ["review", str(queue), "--overrides", str(overrides), "--resolve", "d1:currency=USD"],
    )
    assert res.exit_code == 0, res.output
    assert "Recorded 1 override" in res.output
    rows = [json.loads(line) for line in overrides.read_text().splitlines() if line.strip()]
    assert rows == [{"doc_id": "d1", "path": "currency", "value": "USD"}]


def test_review_resolve_many(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app,
        [
            "review",
            str(queue),
            "--overrides",
            str(overrides),
            "--resolve",
            "d1:currency=USD",
            # value may itself contain ':' and '=' (split is on the first of each).
            "--resolve",
            "d2:note=key=val:extra",
        ],
    )
    assert res.exit_code == 0, res.output
    rows = [json.loads(line) for line in overrides.read_text().splitlines() if line.strip()]
    assert rows == [
        {"doc_id": "d1", "path": "currency", "value": "USD"},
        {"doc_id": "d2", "path": "note", "value": "key=val:extra"},
    ]


def test_review_resolve_malformed(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app,
        ["review", str(queue), "--overrides", str(overrides), "--resolve", "d1-currency-USD"],
    )
    assert res.exit_code == 2
    assert "invalid --resolve spec" in res.output.lower()
    # Nothing is written when any spec is malformed.
    assert not overrides.exists()


def test_review_resolve_empty_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app,
        ["review", str(queue), "--overrides", str(overrides), "--resolve", "d1:=USD"],
    )
    assert res.exit_code == 2
    assert "empty doc_id or path" in res.output.lower()


def test_calibrate_happy_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import random

    labeled = tmp_path / "labels.jsonl"
    rng = random.Random(0)
    rows = []
    for share, p, n in [(0.25, 0.3, 40), (0.5, 0.55, 40), (0.75, 0.8, 40), (1.0, 0.78, 60)]:
        for _ in range(n):
            rows.append(
                {"winning_share": share, "k": 4, "entropy": 0.0, "correct": rng.random() < p}
            )
    labeled.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "cal.json"
    res = runner.invoke(
        app, ["calibrate", "--labeled", str(labeled), "--out", str(out), "--method", "isotonic"]
    )
    assert res.exit_code == 0, res.output
    assert out.exists()
    cal = json.loads(out.read_text())
    assert cal["method"] == "isotonic"
    assert cal["fingerprint"]["labeled_set_hash"] != ""


def test_calibrate_refuses_too_few(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    labeled.write_text(
        "\n".join(
            json.dumps({"winning_share": 0.5, "k": 4, "correct": i % 2 == 0}) for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "cal.json"
    res = runner.invoke(app, ["calibrate", "--labeled", str(labeled), "--out", str(out)])
    assert res.exit_code == 1
    assert "refused" in res.output.lower()


def test_calibrate_bad_method(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    labeled.write_text('{"winning_share": 1.0, "k": 4, "correct": true}\n', encoding="utf-8")
    out = tmp_path / "cal.json"
    res = runner.invoke(
        app, ["calibrate", "--labeled", str(labeled), "--out", str(out), "--method", "bogus"]
    )
    assert res.exit_code == 2


def test_review_empty_queue(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    queue.write_text("", encoding="utf-8")
    res = runner.invoke(app, ["review", str(queue), "--list"])
    assert res.exit_code == 0
    assert "empty" in res.output.lower()


def _write_queue(tmp_path):  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    queue.write_text(
        json.dumps({"doc_id": "d1", "path": "currency", "candidates": ["USD", "EUR"]})
        + "\n"
        + json.dumps({"doc_id": "d2", "path": "total", "candidates": [100, 200]})
        + "\n",
        encoding="utf-8",
    )
    return queue


def test_review_export_two_item_queue_csv(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = _write_queue(tmp_path)
    dest = tmp_path / "queue.csv"
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app, ["review", str(queue), "--export", str(dest), "--overrides", str(overrides)]
    )
    assert res.exit_code == 0, res.output
    text = dest.read_text(encoding="utf-8")
    assert text.startswith("doc_id,path,candidates")
    assert "d1,currency,USD; EUR" in text
    assert "d2,total,100; 200" in text
    assert not overrides.exists()


def test_review_export_two_item_queue_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = _write_queue(tmp_path)
    dest = tmp_path / "queue.json"
    res = runner.invoke(app, ["review", str(queue), "--export", str(dest)])
    assert res.exit_code == 0, res.output
    payload = json.loads(dest.read_text(encoding="utf-8"))
    assert payload == [
        {"doc_id": "d1", "path": "currency", "candidates": ["USD", "EUR"]},
        {"doc_id": "d2", "path": "total", "candidates": [100, 200]},
    ]


def test_review_export_empty_queue_header_only(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = tmp_path / "queue.jsonl"
    queue.write_text("", encoding="utf-8")
    dest = tmp_path / "empty.csv"
    res = runner.invoke(app, ["review", str(queue), "--export", str(dest)])
    assert res.exit_code == 0, res.output
    assert dest.read_text(encoding="utf-8").strip() == "doc_id,path,candidates"

    dest_json = tmp_path / "empty.json"
    res_json = runner.invoke(app, ["review", str(queue), "--export", str(dest_json)])
    assert res_json.exit_code == 0, res_json.output
    assert json.loads(dest_json.read_text(encoding="utf-8")) == []


def test_review_export_and_resolve_conflict(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = _write_queue(tmp_path)
    dest = tmp_path / "queue.csv"
    overrides = tmp_path / "overrides.jsonl"
    res = runner.invoke(
        app,
        [
            "review",
            str(queue),
            "--export",
            str(dest),
            "--resolve",
            "d1:currency=USD",
            "--overrides",
            str(overrides),
        ],
    )
    assert res.exit_code == 2
    assert "--export" in res.output and "--resolve" in res.output
    assert not dest.exists()
    assert not overrides.exists()


def test_review_export_format_override_and_unknown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    queue = _write_queue(tmp_path)
    dest = tmp_path / "queue.txt"
    res = runner.invoke(app, ["review", str(queue), "--export", str(dest), "--format", "json"])
    assert res.exit_code == 0, res.output
    assert isinstance(json.loads(dest.read_text(encoding="utf-8")), list)

    dest2 = tmp_path / "queue.txt"
    bad = runner.invoke(app, ["review", str(queue), "--export", str(dest2)])
    assert bad.exit_code == 2
    assert "cannot infer format" in bad.output.lower()


def test_no_args_shows_help() -> None:
    res = runner.invoke(app, [])
    assert res.exit_code in (0, 2)
    assert "run" in res.output and "calibrate" in res.output


# Config WITHOUT a load_docs hook -> the CLI text-directory fallback is used.
TEXTDIR_PROJECT = """
from pydantic import BaseModel
from quorum_extract import ProjectConfig, QuorumConfig, FakeExtractor

class Note(BaseModel):
    word_count: int

def _fn(doc):
    return {"word_count": len(doc["text"].split())}

e1 = FakeExtractor("e1", fn=_fn, cost_usd=0.0)
e2 = FakeExtractor("e2", fn=_fn, cost_usd=0.0)

config = ProjectConfig(
    schema=Note,
    extractors=[e1.to_spec(), e2.to_spec()],
    quorum=QuorumConfig(min_agreement=0.5),
)
"""


def test_run_text_directory_fallback(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = tmp_path / "project.py"
    project.write_text(TEXTDIR_PROJECT, encoding="utf-8")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("one two three", encoding="utf-8")
    (docs_dir / "b.md").write_text("hello world", encoding="utf-8")
    (docs_dir / "ignore.json").write_text("{}", encoding="utf-8")  # not loaded

    res = runner.invoke(app, ["run", str(docs_dir), "--config", str(project), "--format", "json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    ids = {r["doc_id"] for r in payload["records"]}
    assert ids == {"a", "b"}  # only .txt/.md, by stem


def _text_dir_project(tmp_path):  # type: ignore[no-untyped-def]
    project = tmp_path / "project.py"
    project.write_text(TEXTDIR_PROJECT, encoding="utf-8")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("one two three", encoding="utf-8")
    (docs_dir / "b.md").write_text("hello world", encoding="utf-8")
    return str(project), docs_dir


def test_run_doc_selects_one_of_two_fixtures(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project, docs_dir = _text_dir_project(tmp_path)
    res = runner.invoke(
        app, ["run", str(docs_dir), "--config", project, "--format", "json", "--doc", "a"]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert [r["doc_id"] for r in payload["records"]] == ["a"]
    assert payload["budget"]["docs_total"] == 1


def test_run_doc_missing_exits_2(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project, docs_dir = _text_dir_project(tmp_path)
    res = runner.invoke(
        app,
        ["run", str(docs_dir), "--config", project, "--format", "json", "--doc", "missing"],
    )
    assert res.exit_code == 2
    assert "unknown --doc" in res.output.lower()
    assert "missing" in res.output


def test_run_without_doc_flag_unchanged(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project, docs_dir = _text_dir_project(tmp_path)
    res = runner.invoke(app, ["run", str(docs_dir), "--config", project, "--format", "json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert {r["doc_id"] for r in payload["records"]} == {"a", "b"}
    assert payload["budget"]["docs_total"] == 2


def test_run_doc_merges_existing_out_by_doc_id(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = write_project(tmp_path)
    out = tmp_path / "results.jsonl"
    full = runner.invoke(
        app, ["run", str(tmp_path), "--config", project, "--out", str(out), "--format", "json"]
    )
    assert full.exit_code == 0, full.output
    before = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert {r["doc_id"] for r in before} == {"d1", "d2"}

    subset = runner.invoke(
        app,
        [
            "run",
            str(tmp_path),
            "--config",
            project,
            "--out",
            str(out),
            "--doc",
            "d1",
            "--format",
            "json",
        ],
    )
    assert subset.exit_code == 0, subset.output
    payload = json.loads(subset.output)
    assert [r["doc_id"] for r in payload["records"]] == ["d1"]
    assert payload["budget"]["docs_total"] == 1

    after = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert [r["doc_id"] for r in after] == ["d1", "d2"]


def test_run_doc_queue_only_selected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    src = PROJECT_SRC.replace(
        'QuorumConfig(min_agreement=0.66, escalate_tier=1, escalation_merge="strong_wins")',
        "QuorumConfig(min_agreement=0.66)",
    )
    project = tmp_path / "project.py"
    project.write_text(src, encoding="utf-8")
    queue = tmp_path / "queue.jsonl"
    res = runner.invoke(
        app,
        [
            "run",
            str(tmp_path),
            "--config",
            str(project),
            "--doc",
            "d2",
            "--queue",
            str(queue),
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert [r["doc_id"] for r in payload["records"]] == ["d2"]
    # d2 is unanimous; queue should stay empty (d1 would have been queued).
    assert not queue.exists() or queue.read_text(encoding="utf-8").strip() == ""


def test_run_no_documents_errors(tmp_path) -> None:  # type: ignore[no-untyped-def]
    project = tmp_path / "project.py"
    project.write_text(TEXTDIR_PROJECT, encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    res = runner.invoke(app, ["run", str(empty), "--config", str(project)])
    assert res.exit_code != 0


def test_calibrate_with_config_fingerprint(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import random

    project = tmp_path / "project.py"
    project.write_text(TEXTDIR_PROJECT, encoding="utf-8")
    labeled = tmp_path / "labels.jsonl"
    rng = random.Random(0)
    rows = []
    for share, p, n in [(0.25, 0.3, 40), (0.5, 0.55, 40), (0.75, 0.8, 40), (1.0, 0.78, 60)]:
        for _ in range(n):
            rows.append(
                {"winning_share": share, "k": 2, "entropy": 0.0, "correct": rng.random() < p}
            )
    labeled.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "cal.json"
    res = runner.invoke(
        app,
        ["calibrate", "--labeled", str(labeled), "--out", str(out), "--config", str(project)],
    )
    assert res.exit_code == 0, res.output
    cal = json.loads(out.read_text())
    # With --config, schema + extractor-set fingerprints are recorded.
    assert cal["fingerprint"]["schema_hash"] != ""
    assert cal["fingerprint"]["extractor_set_hash"] != ""


def test_calibrate_invalid_labeled_row(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    labeled.write_text('{"k": 4}\n', encoding="utf-8")  # missing required keys
    out = tmp_path / "cal.json"
    res = runner.invoke(app, ["calibrate", "--labeled", str(labeled), "--out", str(out)])
    assert res.exit_code == 2
    assert "invalid labeled set" in res.output.lower()


# --------------------------------------------------------------------------- #
# active-learning loop: merge-labels + calibrate --holdout/--baseline
# --------------------------------------------------------------------------- #


def _write_labels(path, rows) -> None:  # type: ignore[no-untyped-def]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _label_rows(n_per_share: int, seed: int, *, doc_prefix: str = "d"):  # type: ignore[no-untyped-def]
    import random

    rng = random.Random(seed)
    rows = []
    index = 0
    for share in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0):
        for _ in range(n_per_share):
            rows.append(
                {
                    "winning_share": share,
                    "k": 4,
                    "entropy": 0.0,
                    "correct": rng.random() < share,
                    "doc_id": f"{doc_prefix}{index}",
                    "path": "total",
                }
            )
            index += 1
    return rows


def test_merge_labels_replaces_and_appends(tmp_path) -> None:  # type: ignore[no-untyped-def]
    base = tmp_path / "base.jsonl"
    new = tmp_path / "new.jsonl"
    out = tmp_path / "merged.jsonl"
    _write_labels(
        base,
        [
            {"winning_share": 0.5, "k": 4, "correct": True, "doc_id": "d1", "path": "total"},
            {"winning_share": 0.9, "k": 4, "correct": True, "doc_id": "d2", "path": "total"},
        ],
    )
    _write_labels(
        new,
        [
            # A correction for d1, and a genuinely new row.
            {"winning_share": 0.5, "k": 4, "correct": False, "doc_id": "d1", "path": "total"},
            {"winning_share": 0.3, "k": 4, "correct": False, "doc_id": "d3", "path": "total"},
        ],
    )

    res = runner.invoke(app, ["merge-labels", str(base), str(new), "--out", str(out)])

    assert res.exit_code == 0, res.output
    merged = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert [(r["doc_id"], r["correct"]) for r in merged] == [
        ("d1", False),
        ("d2", True),
        ("d3", False),
    ]
    assert "1 replaced" in res.output


def test_merge_labels_rejects_an_invalid_row(tmp_path) -> None:  # type: ignore[no-untyped-def]
    base = tmp_path / "base.jsonl"
    new = tmp_path / "new.jsonl"
    _write_labels(base, [{"winning_share": 0.5, "k": 4, "correct": True}])
    new.write_text('{"k": 4}\n', encoding="utf-8")

    res = runner.invoke(
        app, ["merge-labels", str(base), str(new), "--out", str(tmp_path / "o.jsonl")]
    )

    assert res.exit_code == 2
    assert "invalid labeled set" in res.output.lower()


def test_calibrate_without_holdout_says_so(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    _write_labels(labeled, _label_rows(40, seed=0))

    res = runner.invoke(
        app, ["calibrate", "--labeled", str(labeled), "--out", str(tmp_path / "cal.json")]
    )

    assert res.exit_code == 0, res.output
    assert "--holdout" in res.output


def test_calibrate_reports_a_held_out_score(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    _write_labels(labeled, _label_rows(40, seed=1))

    res = runner.invoke(
        app,
        [
            "calibrate",
            "--labeled",
            str(labeled),
            "--out",
            str(tmp_path / "cal.json"),
            "--holdout",
            "0.25",
            "--seed",
            "3",
        ],
    )

    assert res.exit_code == 0, res.output
    assert "brier=" in res.output
    assert "ece=" in res.output
    # The fit used the training half only, not all 240 rows.
    assert "on 180 examples" in res.output


def test_calibrate_holdout_is_reproducible(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    _write_labels(labeled, _label_rows(40, seed=2))
    args = [
        "calibrate",
        "--labeled",
        str(labeled),
        "--out",
        str(tmp_path / "cal.json"),
        "--holdout",
        "0.25",
        "--seed",
        "9",
    ]

    first = runner.invoke(app, args)
    second = runner.invoke(app, args)

    assert first.exit_code == second.exit_code == 0
    assert first.output == second.output


def test_calibrate_rejects_a_holdout_that_empties_a_side(tmp_path) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    _write_labels(labeled, _label_rows(40, seed=4))

    res = runner.invoke(
        app,
        [
            "calibrate",
            "--labeled",
            str(labeled),
            "--out",
            str(tmp_path / "cal.json"),
            "--holdout",
            "1.5",
        ],
    )

    assert res.exit_code == 2
    assert "bad holdout" in res.output.lower()


def test_calibrate_compares_against_a_baseline(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The one thing a user wants after labelling another batch: did it help?"""
    thin = tmp_path / "thin.jsonl"
    full = tmp_path / "full.jsonl"
    _write_labels(thin, _label_rows(10, seed=5))
    _write_labels(full, _label_rows(60, seed=5))

    baseline_cal = tmp_path / "baseline.json"
    first = runner.invoke(
        app,
        ["calibrate", "--labeled", str(thin), "--out", str(baseline_cal), "--min-examples", "20"],
    )
    assert first.exit_code == 0, first.output

    second = runner.invoke(
        app,
        [
            "calibrate",
            "--labeled",
            str(full),
            "--out",
            str(tmp_path / "cal.json"),
            "--holdout",
            "0.25",
            "--seed",
            "1",
            "--baseline",
            str(baseline_cal),
        ],
    )

    assert second.exit_code == 0, second.output
    assert "Baseline on the same holdout" in second.output
    assert "Calibration" in second.output
    assert "brier " in second.output


@pytest.mark.parametrize("contents", ["", "  \n", "{}", '{"method":"isotonic","models":{}}'])
def test_calibrate_rejects_an_invalid_baseline(tmp_path, contents: str) -> None:  # type: ignore[no-untyped-def]
    labeled = tmp_path / "labels.jsonl"
    _write_labels(labeled, _label_rows(40, seed=6))
    bogus = tmp_path / "bogus.json"
    bogus.write_text(contents, encoding="utf-8")
    out = tmp_path / "cal.json"

    res = runner.invoke(
        app,
        [
            "calibrate",
            "--labeled",
            str(labeled),
            "--out",
            str(out),
            "--holdout",
            "0.25",
            "--baseline",
            str(bogus),
        ],
    )

    assert res.exit_code == 2
    assert "baseline" in res.output.lower()
    assert "brier=" not in res.output
    assert not out.exists()
