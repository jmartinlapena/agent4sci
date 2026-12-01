import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from agent4sci.cli import main
from agent4sci.era import exclusive, load, priorities, write


@pytest.fixture
def workspace():
    # Inherit the checkout ACL (also works on managed Windows workspaces).
    work = Path.cwd() / ("_era_test_" + uuid.uuid4().hex)
    work.mkdir()
    try:
        yield work
    finally:
        shutil.rmtree(work)


def spec(work, **options):
    p = work / "config.json"
    cfg = dict(name="test-era", project="fixture", image="fixture", model="codex-5.4",
               review_model="gpt-6.2-astra", adapter=str(Path(__file__).with_name("era_fixture.py").resolve()),
               iterations=3, trial_seconds=5, gpu_seconds=30, evaluation_seconds=5, model_seconds=5,
               model_calls=7, wall_seconds=600, c_puct=1, explore_every=2)
    cfg.update(options)
    write(p, cfg)
    return p


def run(p, *args):
    return main(["run", "--era", str(p), "--out", str(p.parent), *args])


def test_futs_matches_reference_and_propagates_visits():
    nodes = {"A": dict(score=.8, parent=None), "B": dict(score=.1, parent="A"),
             "C": dict(score=.3, parent="B")}
    info = priorities(nodes, [], 1.0)
    assert [info[k]["visits"] for k in nodes] == [2, 2, 1]
    assert [info[k]["rank"] for k in nodes] == [1, 0, .5]
    assert info["C"]["puct"] == pytest.approx(.5 + 5**.5 / 6)
    info = priorities(nodes, [{"parent": "C", "status": "failed"}], 1)
    assert info["A"]["visits"] == 3 and info["C"]["expansions"] == 1
    nodes["B"]["score"] = nodes["C"]["score"]
    info = priorities(nodes, [], 1)
    assert info["B"]["rank"] == info["C"]["rank"]


def test_end_to_end_and_resume(workspace):
    p = spec(workspace)
    assert run(p, "--dry-run") == 0
    root = workspace / "test-era"
    assert not root.exists()
    assert run(p, "--skills") == 0
    tree = load(root / "tree.json")
    assert tree["status"] == "awaiting_human_review"
    assert tree["attempts"][1]["parent"] != "A" and tree["attempts"][1]["selection"] == "exploration"
    assert tree["frozen"]["id"] == "trial-0002"
    assert tree["model_calls"] == 6 and tree["gpu_seconds"] == 8
    assert all((root / n).is_file() for n in ("SUMMARY.md", "METHODOLOGY.md", "EVAL_RESULTS.md", "AUDIT_RESULTS.md",
                                               "hillclimb_logs.jsonl", "eval_logs.jsonl"))
    assert run(p, "--skills") == 0 and tree == load(root / "tree.json")
    assert main(["watch", str(root)]) == 0
    (root / "seeds/B/solution.py").write_text("different")
    with pytest.raises(ValueError, match="changed"):
        run(p, "--skills")


def test_rejected_and_compromised_are_retained(workspace):
    p = spec(workspace, invalid=True, audit="COMPROMISED")
    assert run(p) == 2
    tree = load(workspace / "test-era/tree.json")
    assert tree["status"] == "quarantined" and set(tree["nodes"]) == {"A", "B", "C"}
    assert all(a["status"] == "failed" for a in tree["attempts"])
    with pytest.raises(ValueError, match="audit"):
        main(["review", str(workspace / "test-era"), "--decision", "promote", "--reason", "changed"])


def test_human_decisions_are_append_only(workspace):
    p = spec(workspace, iterations=1)
    assert run(p) == 0
    root = workspace / "test-era"
    for decision in ("defer", "promote", "promote"):
        assert main(["review", str(root), "--decision", decision, "--reason", "paired comparison"]) == 0
    assert [r["decision"] for r in load(root / "human-decisions.json")] == ["defer", "promote"]


def test_exhaustion_and_no_recharge(workspace):
    p = spec(workspace, iterations=10, gpu_seconds=7)
    assert run(p) == 0
    tree = load(workspace / "test-era/tree.json")
    assert len(tree["attempts"]) == 1 and tree["gpu_seconds"] == 4
    assert run(p) == 0 and tree == load(workspace / "test-era/tree.json")


def test_valid_target_then_reserved_replication_before_freeze(workspace):
    p = spec(workspace, iterations=4, valid_target=2, replication_seconds=5)
    assert run(p) == 0
    folder = workspace / "test-era"
    tree = load(folder / "tree.json")
    assert len(tree["attempts"]) == 2 and all(a["status"] == "valid" for a in tree["attempts"])
    assert tree["frozen"]["id"] == tree["replication"]["selected"] == "B"
    assert tree["gpu_seconds"] == sum(a["gpu_charged"] for a in tree["attempts"]) + 5 + load(folder/"stages/eval/measurement.json")["gpu_seconds"]
    assert run(p) == 0 and load(folder/"tree.json") == tree


def test_campaign_rejects_conflicting_cli_budget(workspace):
    p = spec(workspace)
    with pytest.raises(SystemExit) as exc:
        run(p, "--hours=12")
    assert exc.value.code == 2 and not (workspace / "test-era").exists()


def test_adapter_peer_selection_and_trial_columns(workspace):
    import csv
    adapter = workspace / "adapter_test.py"
    fixture = Path(__file__).with_name("era_fixture.py").read_text(encoding="utf-8")
    adapter.write_text(fixture + '''

FixtureDriver = Driver
class Driver(FixtureDriver):
    trial_columns = {"judge_status":"unscored", "training_protocol":None}
    def select_peers(self, nodes, parent, limit):
        return [key for key in reversed(nodes) if key != parent["id"]][:limit]
    def execute(self, source, work, seconds, stage):
        return {**super().execute(source, work, seconds, stage), "judge_status":"accepted"}
''', encoding="utf-8")
    p = spec(workspace, adapter=str(adapter), iterations=1, peer_context=1)
    assert run(p) == 0
    out = workspace/"test-era"
    trial = load(out/"tree.json")["attempts"][0]
    assert trial["inspirations"] == ["C"] and trial["measurement_fields"]["judge_status"] == "accepted"
    with (out/"trials.csv").open(newline="",encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
        assert row["judge_status"] == "accepted" and row["training_protocol"] == ""


def test_crash_is_not_resubmitted(workspace):
    p = spec(workspace, break_once=True, iterations=1)
    with pytest.raises(KeyboardInterrupt):
        run(p)
    assert run(p) == 0
    tree = load(workspace / "test-era/tree.json")
    assert len(tree["attempts"]) == 1 and tree["attempts"][0]["status"] == "failed"
    assert tree["attempts"][0]["gpu_charged"] == 5 and tree["model_calls"] == 4


def test_duplicate_is_free_and_lock_excludes_second_supervisor(workspace):
    p = spec(workspace, duplicate=True, model_calls=4)
    root = workspace / "test-era"
    with exclusive(root), pytest.raises(OSError):
        run(p)
    assert run(p) == 0
    tree = load(root / "tree.json")
    assert len(tree["attempts"]) == 1 and tree["attempts"][0]["status"] == "duplicate"
    assert tree["gpu_seconds"] == 2
    cfg = load(p)
    cfg["c_puct"] = 2
    write(p, cfg)
    with pytest.raises(ValueError, match="changed"):
        run(p)


@pytest.mark.parametrize("options,decision,champion,origin,exit_code", [
    ({}, "promote", "trial-0002", "agent", 0),
    ({"gain": 0.0}, "retain", "A", "agent", 0),
    ({"gain": -.05}, "retain", "A", "agent", 0),
    ({"decision": "retain"}, "retain", "A", "agent", 0),
    ({"iterations": 1}, "retain", "A", "agent", 0),
    ({"gain": 0.0, "decision": "promote"}, "retain", "A", "supervisor", 2),
    ({"compare_to": "B"}, "retain", "A", "supervisor", 2),
    ({"audit": "COMPROMISED"}, "retain", "A", "supervisor", 2),
    ({"unavailable": True}, "retain", "A", "supervisor", 2),
])
def test_autonomous_champion(workspace, options, decision, champion, origin, exit_code):
    p = spec(workspace, promotion_incumbent="A", model_calls=7, **options)
    root = workspace / "test-era"
    assert run(p) == exit_code
    before = load(root / "tree.json")
    receipt = load(root / "promotion.json")
    assert (receipt["decision"], receipt["selected"]["id"], receipt["origin"]) == (decision, champion, origin)
    assert before["status"] == ("completed" if exit_code == 0 else "quarantined")
    assert before["model_calls"] <= 7 and len(before["attempts"]) == options.get("iterations", 3)
    assert (root / "champion/solution.py").read_text() == champion
    assert (root / "champion/solution.py").read_bytes() == (root / before["nodes"][champion]["source"]).read_bytes()
    assert run(p) == exit_code and before == load(root / "tree.json") and receipt == load(root / "promotion.json")
    (root / "champion/solution.py").write_text("different")
    with pytest.raises(ValueError, match="promotion"):
        run(p)


def test_module_exit_code_for_quarantined_run(workspace):
    p = spec(workspace, promotion_incumbent="A", audit="INCONCLUSIVE", iterations=1)
    result = subprocess.run([sys.executable, "-m", "agent4sci", "run", "--era", str(p),
                             "--out", str(workspace)], capture_output=True)
    assert result.returncode == 2, result.stderr
    assert load(workspace / "test-era/promotion.json")["decision"] == "retain"


def test_inherited_branch_is_researchable_without_repeating_its_confirmation(workspace):
    p = spec(workspace, promotion_incumbent="A", confirm_new_or_incumbent=True, inherited_score=1.0, iterations=1)
    assert run(p) == 0
    state = load(workspace / "test-era/tree.json")
    assert state["attempts"][0]["parent"] == "B"
    assert state["nodes"]["B"]["score"] == 1 and state["frozen"]["id"] == "A"
