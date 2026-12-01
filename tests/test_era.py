import shutil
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


def test_campaign_rejects_conflicting_cli_budget(workspace):
    p = spec(workspace)
    with pytest.raises(SystemExit) as exc:
        run(p, "--hours=12")
    assert exc.value.code == 2 and not (workspace / "test-era").exists()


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
