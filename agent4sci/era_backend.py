"""Agent4Sci stage backend for ERA. Only the operator's adapter runs on the host."""
import importlib.util
import csv
import io
import subprocess
import time
from pathlib import Path

from agent4sci.backends.base import Backend
from agent4sci.era import atomic, closing_calls, digest, exclusive, finite, label, load, program_file, research_skills, select, write


class EraBackend(Backend):
    def __init__(self, config, adapter, signatures, directory, dry_run=False):
        super().__init__(dry_run)
        self.cfg, self.signatures, self.directory = config, signatures, directory
        spec = importlib.util.spec_from_file_location("agent4sci_trusted_campaign", adapter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.driver = module.Driver(config, directory, adapter.parent)
        self.file = directory / "tree.json"

    def session(self):
        return exclusive(self.directory)

    def save(self):
        write(self.file, self.state)
        out = io.StringIO(newline="")
        rows = csv.writer(out, lineterminator="\n")
        columns = getattr(self.driver, "trial_columns", {})
        rows.writerow(("id", "parent", "family", "selection", "status", "started_unix", "finished_unix",
                       "gpu_seconds", "tokens_reported", "reward", "hypothesis", "reason", *columns))
        for a in self.state["attempts"]:
            node = self.state["nodes"].get(a["id"], {})
            rows.writerow((a["id"], a["parent"], a.get("family"), a["selection"], a["status"], a.get("started"),
                           a.get("finished"), a.get("gpu_charged"), a.get("tokens"), node.get("score"),
                           a.get("hypothesis"), a.get("reason"),
                           *(a.get("measurement_fields", {}).get(k, default) for k, default in columns.items())))
        atomic(self.directory / "trials.csv", out.getvalue().encode())

    def initialize(self):
        if self.file.is_file():
            self.state = load(self.file)
            if self.state["signatures"] != self.signatures:
                raise ValueError("Campaign, adapter, resources or Agent4Sci revision changed")
            for node in self.state["nodes"].values():
                program_file(self.directory, node)
            return
        nodes = {}
        for seed in self.driver.seeds():
            key = label(seed["id"])
            if key in nodes or key.startswith("trial-") or (seed["parent"] is not None and seed["parent"] not in nodes):
                raise ValueError(f"Invalid warm-start lineage: {key}")
            path = Path("seeds") / key / "solution.py"
            code = seed["program"].encode()
            atomic(self.directory / path, code)
            nodes[key] = {"id": key, "parent": seed["parent"], "family": seed["family"],
                          "score": finite(seed["score"]), "metrics": seed["metrics"],
                          "source": path.as_posix(), "sha256": digest(code)}
        if not nodes:
            raise ValueError("At least one measured seed is required")
        if "promotion_incumbent" in self.cfg and self.cfg["promotion_incumbent"] not in nodes:
            raise ValueError("The promotion incumbent must be a measured starting solution")
        self.state = {"version": 1, "signatures": self.signatures, "nodes": nodes, "attempts": [],
                      "stages": {}, "model_calls": 0, "tokens_reported": 0, "gpu_seconds": 0,
                      "started": time.time(), "status": "searching"}
        self.save()

    def model(self, stage, prompt, evidence, work):
        # A paid request is reserved before dispatch. A completed receipt is reusable.
        receipt = work / "model-result.json"
        if receipt.is_file():
            return load(receipt)
        if self.state["model_calls"] >= self.cfg["model_calls"]:
            raise RuntimeError("Model-call budget exhausted")
        time_left = int(self.state["started"] + self.cfg["wall_seconds"] - time.time())
        limit = min(time_left, self.cfg["model_seconds"])
        if limit <= 0:
            raise RuntimeError("Campaign deadline reached")
        if (work / "model-call.json").exists():
            archive = work / f"incomplete-call-{self.state['model_calls']:04d}"
            archive.mkdir(exist_ok=True)
            for name in ("model-call.json", "schema.json", "prompt.txt", "events.jsonl", "model.stderr", "response.json"):
                artifact = work / name
                if artifact.is_file():
                    artifact.rename(archive / name)
        self.state["model_calls"] += 1
        self.save()
        answer = self.driver.agent(stage, prompt, evidence, work, limit)
        tokens = answer.get("tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("Invalid reported token usage")
        write(receipt, answer)
        return answer

    def available(self):
        reserved = self.cfg["evaluation_seconds"] + self.cfg.get("replication_seconds", 0)
        return int(self.cfg["gpu_seconds"] - self.state["gpu_seconds"] - reserved)

    def history(self):
        return {"nodes": [{k: n[k] for k in ("id", "parent", "family", "score", "metrics")}
                          for n in self.state["nodes"].values()],
                "attempts": [{k: a[k] for k in ("id", "parent", "status", "reason", "selection", "family",
                                                 "hypothesis", "prediction", "discard", "inspirations") if k in a}
                             for a in self.state["attempts"]]}

    def consume(self, attempt, measurement):
        charged = finite(measurement["gpu_seconds"])
        if not 0 <= charged <= attempt["gpu_limit"]:
            raise ValueError("Invalid GPU accounting in adapter receipt")
        valid = measurement.get("status") == "valid"
        if valid:
            score = finite(measurement["score"])
            if not isinstance(measurement.get("metrics"), dict):
                raise ValueError("Missing official measurements")
        attempt["gpu_charged"] = charged
        self.state["gpu_seconds"] += charged
        columns = getattr(self.driver, "trial_columns", {})
        if columns:
            attempt["measurement_fields"] = {k: measurement.get(k, default) for k, default in columns.items()}
        if not valid:
            attempt.update(status="failed", reason=str(measurement.get("reason", "Invalid execution")))
            return
        n = attempt["id"]
        self.state["nodes"][n] = {"id": n, "parent": attempt["parent"], "family": attempt["family"],
                                 "score": score, "metrics": measurement["metrics"],
                                 "source": f"trials/{n}/solution.py", "sha256": attempt["sha256"]}
        attempt["status"] = "valid"

    def trial(self, step, attempt):
        work = self.directory / "trials" / attempt["id"]
        work.mkdir(parents=True, exist_ok=True)
        node = self.state["nodes"][attempt["parent"]]
        try:
            if attempt["status"] == "generating":
                if attempt.get("dispatched") and not (work / "model-result.json").is_file():
                    raise ValueError("Interrupted generation without receipt; request conserved in budget")
                attempt["dispatched"] = True
                self.save()
                evidence = {"parent": node["id"], "program": program_file(self.directory, node),
                            "history": self.history(), "id": attempt["id"]}
                limit = self.cfg.get("peer_context", 1)
                if hasattr(self.driver, "select_peers"):
                    ids = self.driver.select_peers(self.state["nodes"], node, limit)
                    if len(ids) > limit or len(set(ids)) != len(ids) or any(
                            key == node["id"] or key not in self.state["nodes"] for key in ids):
                        raise ValueError("Invalid research examples from campaign adapter")
                    peers = [self.state["nodes"][key] for key in ids]
                else:
                    peers = sorted(self.state["nodes"].values(), key=lambda n: -n["score"])
                    peers = [n for n in peers if n["family"] != node["family"]][:limit]
                attempt["inspirations"] = [n["id"] for n in peers]
                evidence["other_programs"] = {n["id"]: program_file(self.directory, n) for n in peers}
                if self.skills:
                    evidence["research_skills"] = self.skills
                proposal = self.model("hillclimb", step.prompt_text, evidence, work)
                attempt["tokens"] = proposal.get("tokens")
                self.state["tokens_reported"] += attempt["tokens"] or 0
                for field in ("hypothesis", "prediction", "discard", "family", "program"):
                    if not isinstance(proposal.get(field), str) or not proposal[field].strip():
                        raise ValueError(f"Missing proposal field {field}")
                code = proposal["program"].encode()
                if len(code) > 256 * 1024:
                    raise ValueError("Program exceeds 256 KiB")
                attempt.update(family=proposal["family"], sha256=digest(code), hypothesis=proposal["hypothesis"],
                               prediction=proposal["prediction"], discard=proposal["discard"])
                atomic(work / "solution.py", code)
                if any(n["sha256"] == attempt["sha256"] for n in self.state["nodes"].values()):
                    attempt.update(status="duplicate", reason="Identical source already evaluated")
                    self.save()
                    return
                attempt["status"] = "generated"
                self.save()
            receipt = work / "measurement.json"
            if attempt["status"] == "executing" and not receipt.is_file():
                # The worker may still be alive. Its internal deadline is also enforced in Docker.
                self.driver.recover(work)
                if not receipt.is_file():
                    self.consume(attempt, {"status": "failed", "reason": "Interrupted without receipt",
                                           "gpu_seconds": attempt["gpu_limit"]})
                    self.save()
                    return
            if not receipt.is_file():
                remaining = int(self.state["started"] + self.cfg["wall_seconds"] - time.time()
                                - self.cfg["evaluation_seconds"] - self.cfg.get("replication_seconds", 0)
                                - closing_calls(self.cfg) * self.cfg["model_seconds"])
                attempt["gpu_limit"] = min(attempt["gpu_limit"], max(0, remaining))
                if not attempt["gpu_limit"]:
                    raise ValueError("Deadline reached before execution")
                attempt["status"] = "executing"
                self.save()
                result = self.driver.execute(work / "solution.py", work, attempt["gpu_limit"], "development")
                write(receipt, result)
            self.consume(attempt, load(receipt))
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as err:
            if attempt["status"] == "executing":
                if not (work / "measurement.json").is_file():
                    self.driver.recover(work)
                recovered = work / "measurement.json"
                if recovered.is_file():
                    try:
                        self.consume(attempt, load(recovered))
                    except (ValueError, KeyError, TypeError):
                        pass
                    else:
                        self.save()
                        return
                self.state["gpu_seconds"] += attempt["gpu_limit"]
                attempt["gpu_charged"] = attempt["gpu_limit"]
            attempt.update(status="failed", reason=str(err))
        self.save()

    def search(self, step):
        if self.state.get("frozen"):
            return
        attempts = self.state["attempts"]
        if attempts and attempts[-1]["status"] in ("generating", "generated", "executing"):
            self.trial(step, attempts[-1])
        deadline = self.state["started"] + self.cfg["wall_seconds"]
        closing = closing_calls(self.cfg)
        closing_seconds = closing * self.cfg["model_seconds"] + self.cfg["evaluation_seconds"]
        while (self.state["status"] != "replicating" and len(attempts) < self.cfg["iterations"] and self.available() >= 1
               and sum(a["status"] == "valid" for a in attempts) < self.cfg.get("valid_target", self.cfg["iterations"])
               and self.state["model_calls"] < self.cfg["model_calls"] - closing
               and time.time() + closing_seconds + self.cfg.get("replication_seconds", 0) < deadline):
            parent, reason, priorities = select(self.state, self.cfg)
            attempt = {"id": f"trial-{len(attempts) + 1:04d}", "parent": parent,
                       "selection": reason, "priorities": priorities, "status": "generating",
                       "started": time.time(), "gpu_limit": min(self.available(), self.cfg["trial_seconds"])}
            attempts.append(attempt)
            self.save()
            self.trial(step, attempt)
            attempt["finished"] = time.time()
            self.save()
        candidates = list(self.state["nodes"].values())
        if self.cfg.get("confirm_new_or_incumbent"):
            incumbent = self.cfg["promotion_incumbent"]
            candidates = [n for n in candidates if n["id"] == incumbent or n["id"].startswith("trial-")]
        best = max(candidates, key=lambda n: n["score"])
        if "replication_seconds" in self.cfg:
            self.state["status"] = "replicating"
            self.save()
            receipt = self.driver.replicate(candidates, self.cfg["replication_seconds"], deadline - closing_seconds)
            charged = finite(receipt["gpu_seconds"])
            if not 0 <= charged <= self.cfg["replication_seconds"]:
                raise ValueError("Invalid replication GPU accounting")
            best = next((node for node in candidates if node["id"] == receipt["selected"]), None)
            if best is None or best["sha256"] != receipt["sha256"]:
                raise ValueError("Replication selected a different program")
            self.state["gpu_seconds"] += charged
            self.state["replication"] = receipt
        atomic(self.directory / "best_checkpoints" / "solution.py", program_file(self.directory, best).encode())
        self.state["frozen"] = {"id": best["id"], "sha256": best["sha256"], "score": best["score"]}
        self.state["status"] = "frozen"
        self.save()

    def close_step(self, step):
        name = step.name
        if self.state["stages"].get(name) == "done":
            return
        best = self.state["frozen"]
        frozen = self.directory / "best_checkpoints" / "solution.py"
        if digest(frozen.read_bytes()) != best["sha256"]:
            raise ValueError("Frozen candidate changed")
        work = self.directory / "stages" / name
        work.mkdir(parents=True, exist_ok=True)
        evidence = {"frozen": best, "program": frozen.read_text(encoding="utf-8"), "history": self.history()}
        if name == "eval":
            receipt = work / "measurement.json"
            if not receipt.is_file():
                if self.state["stages"].get(name) == "evaluating":
                    self.driver.recover(work)
                    if not receipt.is_file():
                        raise RuntimeError("Final evaluation interrupted without receipt; review before rerun")
                else:
                    self.state["stages"][name] = "evaluating"
                    self.save()
                    time_left = int(self.state["started"] + self.cfg["wall_seconds"] - time.time())
                    cap = min(self.cfg["evaluation_seconds"], time_left)
                    if cap < 1:
                        raise RuntimeError("Deadline reached before frozen evaluation")
                    write(receipt, self.driver.execute(frozen, work, cap, "evaluation"))
            evidence["evaluation"] = load(receipt)
            if self.state["stages"].get(name) == "evaluating":
                used = finite(evidence["evaluation"]["gpu_seconds"])
                if not 0 <= used <= self.cfg["evaluation_seconds"]:
                    raise ValueError("Invalid final GPU accounting")
                self.state["gpu_seconds"] += used
                self.state["stages"][name] = "scored"
                self.save()
            if evidence["evaluation"].get("status") == "valid":
                finite(evidence["evaluation"]["score"])
            elif "promotion_incumbent" not in self.cfg:
                raise RuntimeError("Independent evaluator rejected the frozen candidate")
        if name == "audit":
            evidence["evaluation"] = load(self.directory / "stages/eval/measurement.json")
            evidence["manifest"] = self.driver.audit_evidence(self.directory, self.state)
        report = self.model(name, step.prompt_text, evidence, work)
        files = {"wrapup": [("summary", "SUMMARY.md"), ("methodology", "METHODOLOGY.md")],
                 "eval": [("report", "EVAL_RESULTS.md")], "audit": [("report", "AUDIT_RESULTS.md")]}[name]
        for field, filename in files:
            if not isinstance(report.get(field), str) or not report[field].strip():
                raise ValueError(f"Missing {field} in {name}")
            atomic(self.directory / filename, (report[field] + "\n").encode())
        if name in ("wrapup", "eval"):
            self.write_transcript(name, work)
        self.state["tokens_reported"] += report.get("tokens") or 0
        self.state["stages"][name] = "done"
        if name == "audit":
            self.state["audit"] = report.get("verdict")
            clean_status = "deciding" if "promotion_incumbent" in self.cfg else "awaiting_human_review"
            self.state["status"] = clean_status if report.get("verdict") == "CLEAN" else "quarantined"
        self.save()

    def write_transcript(self, name, work):
        import json
        paths = [work]
        filename = "eval_logs.jsonl"
        if name == "wrapup":
            paths = [*sorted((self.directory / "trials").glob("trial-*")), work]
            filename = "hillclimb_logs.jsonl"
        lines = []
        for folder in paths:
            for path in [*sorted(folder.glob("incomplete-call-*/events.jsonl")), folder / "events.jsonl"]:
                if path.is_file():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        lines.append({"source": path.relative_to(self.directory).as_posix(), "event": json.loads(line)})
            for receipt in ("model-result.json", "measurement.json"):
                if (folder / receipt).is_file():
                    lines.append({"source": (folder / receipt).relative_to(self.directory).as_posix(),
                                  "result": load(folder / receipt)})
        atomic(self.directory / filename, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode())

    def run_stage(self, stage):
        if self.dry_run:
            self._note(f"ERA {stage.name}: {', '.join(s.name for s in stage.steps)}")
            return
        if stage.name == "hillclimb":
            self.skills = research_skills() if stage.skill_mounts else {}
            self.initialize()
        for step in stage.steps:
            if step.name == "hillclimb":
                self.search(step)
            else:
                self.close_step(step)
