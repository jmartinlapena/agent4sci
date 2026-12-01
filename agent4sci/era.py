"""Persistent Flat UCB Tree Search for Agent4Sci campaigns.

The rank/PUCT rule and ancestor visit update follow Google Research's ERA,
implementation/futs.py at 012c2d3957a3a6a249af2bbeeae53bbbd2182558
(Copyright Google LLC, Apache-2.0). This implementation adds warm starts,
equal-score ties, bounded exploration slots and durable attempts.
"""
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(path, obj):
    atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError(f"Invalid campaign or node identifier: {value!r}")
    return value


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("A finite numeric measurement is required")
    return value


def research_skills():
    root = Path(__file__).parent / "skills/agents/skills"
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))}


def closing_calls(cfg):
    return 4 if "promotion_incumbent" in cfg else 3


def campaign(path, skills=False):
    path = Path(path).resolve(strict=True)
    cfg = load(path)
    label(cfg["name"])
    for key in ("iterations", "gpu_seconds", "trial_seconds", "evaluation_seconds",
                "model_seconds", "model_calls", "wall_seconds", "explore_every"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if "promotion_incumbent" in cfg:
        label(cfg["promotion_incumbent"])
    if "confirm_new_or_incumbent" in cfg and (type(cfg["confirm_new_or_incumbent"]) is not bool or "promotion_incumbent" not in cfg):
        raise ValueError("confirm_new_or_incumbent needs a boolean and a measured promotion_incumbent")
    if cfg["gpu_seconds"] <= cfg["evaluation_seconds"] or cfg["model_calls"] <= closing_calls(cfg):
        raise ValueError("Reserve GPU time, one research call and all closing calls")
    if "valid_target" in cfg and (type(cfg["valid_target"]) is not int or not 1 <= cfg["valid_target"] <= cfg["iterations"]):
        raise ValueError("valid_target must fit within the proposal budget")
    if "replication_seconds" in cfg and (type(cfg["replication_seconds"]) is not int or
            not 0 < cfg["replication_seconds"] < cfg["gpu_seconds"] - cfg["evaluation_seconds"]):
        raise ValueError("Replication needs a separate GPU reserve")
    if finite(cfg["c_puct"]) < 0:
        raise ValueError("c_puct must be non-negative")
    if type(cfg.get("peer_context", 1)) is not int or cfg.get("peer_context", 1) < 0:
        raise ValueError("peer_context must be a non-negative integer")
    if cfg["wall_seconds"] <= closing_calls(cfg) * cfg["model_seconds"] + cfg["evaluation_seconds"] + cfg.get("replication_seconds", 0):
        raise ValueError("Wall budget must leave time for search and closing stages")
    adapter = (path.parent / cfg["adapter"]).resolve(strict=True)
    def signature(file):
        data = file.read_bytes()
        if file.suffix.lower() in (".json", ".py", ".md", ".yaml", ".yml", ".sh", ".toml", ".txt"):
            data = data.replace(b"\r\n", b"\n")
        return digest(data)
    sources = {"campaign": signature(path), "adapter": signature(adapter)}
    for name in cfg.get("resources", []):
        sources["resource:" + name] = signature(path.parent / name)
    for name in ("era.py", "era_backend.py", "pipeline.py", "backends/codex_role.py", "prompts/prompts.yaml"):
        sources["agent4sci:" + name] = signature(Path(__file__).parent / name)
    if "promotion_incumbent" in cfg:
        sources["agent4sci:promotion.py"] = signature(Path(__file__).parent / "promotion.py")
        sources["agent4sci:__main__.py"] = signature(Path(__file__).parent / "__main__.py")
    if skills:
        sources.update({"skill:" + n: digest(s.encode()) for n, s in research_skills().items()})
    return cfg, adapter, sources


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".campaign.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if not f.tell():
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # closing the file releases the OS lock, including after process death


def priorities(nodes, attempts, c_puct):
    scores = sorted(n["score"] for n in nodes.values())
    rank = {}
    for i, score in enumerate(scores):
        lo, _ = rank.get(score, (i, i))
        rank[score] = lo, i
    visits = {key: 0 for key in nodes}
    expansions = dict(visits)
    def visit(key):
        while key is not None:
            visits[key] += 1
            key = nodes[key]["parent"]
    for key, node in nodes.items():
        if node["parent"] is not None:
            expansions[node["parent"]] += 1
            visit(key)
    for attempt in attempts:
        if attempt["status"] in ("failed", "duplicate"):
            expansions[attempt["parent"]] += 1
            visit(attempt["parent"])
    bonus = c_puct * math.sqrt(sum(visits.values())) / len(nodes)
    result = {}
    for key, node in nodes.items():
        lo, hi = rank[node["score"]]
        r = (lo + hi) / (2 * (len(nodes) - 1)) if len(nodes) > 1 else 0.5
        result[key] = {"rank": r, "visits": visits[key], "expansions": expansions[key],
                       "puct": r + bonus / (1 + visits[key])}
    return result


def select(state, config):
    info = priorities(state["nodes"], state["attempts"], config["c_puct"])
    slot = (len(state["attempts"]) + 1) % config["explore_every"] == 0
    if slot:
        parent = min(info, key=lambda k: (info[k]["expansions"], info[k]["visits"]))
    else:
        parent = max(info, key=lambda k: info[k]["puct"])
    return parent, "exploration" if slot else "futs", info


def program_file(directory, node):
    code = (directory / node["source"]).read_bytes()
    if digest(code) != node["sha256"]:
        raise ValueError(f"Archived program changed: {node['id']}")
    return code.decode("utf-8")


def review(directory, decision, reason):
    directory = Path(directory).resolve(strict=True)
    if not reason.strip():
        raise ValueError("A scientific rationale is required")
    with exclusive(directory):
        state = load(directory / "tree.json")
        if state.get("promotion"):
            raise ValueError("This campaign has a recorded autonomous decision")
        if state["status"] not in ("awaiting_human_review", "quarantined"):
            raise ValueError("Finish evaluation and audit before recording a decision")
        if decision == "promote" and state.get("audit") != "CLEAN":
            raise ValueError("A candidate with an unresolved audit cannot be promoted")
        frozen = state["frozen"]
        if digest((directory / "best_checkpoints/solution.py").read_bytes()) != frozen["sha256"]:
            raise ValueError("Frozen candidate changed")
        path = directory / "human-decisions.json"
        records = load(path) if path.exists() else []
        record = {"candidate": frozen["id"], "sha256": frozen["sha256"], "decision": decision,
                  "reason": reason.strip(), "evaluation_sha256": digest((directory / "stages/eval/measurement.json").read_bytes())}
        if not records or any(records[-1].get(k) != v for k, v in record.items()):
            records.append({**record, "utc": datetime.now(timezone.utc).isoformat()})
            write(path, records)
        print(f"{decision}: {frozen['id']} ({frozen['sha256'][:12]})")
    return 0
