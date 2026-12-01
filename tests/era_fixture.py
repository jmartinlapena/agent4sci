"""Deterministic scientific adapter for integration tests. Never executes supplied Python."""
import json


class Driver:
    def __init__(self, config, directory, source):
        self.cfg = config

    def seeds(self):
        for key, parent, score in (("A", None, .8), ("B", "A", .35), ("C", "A", .15)):
            yield dict(id=key, parent=parent, score=self.cfg.get("inherited_score", score) if key == "B" else score,
                       program=key, family=key, metrics={"fold": 3})

    def agent(self, stage, prompt, evidence, work, seconds):
        assert prompt and seconds > 0
        if stage == "hillclimb":
            program = evidence["id"]
            if self.cfg.get("duplicate"):
                program = evidence["program"]
            return dict(program=program, family=evidence["parent"], hypothesis="raise score",
                        prediction="increase", discard="no gain", tokens=3)
        if stage == "wrapup":
            return dict(summary="Summary of retained candidates", methodology="Methods", tokens=2)
        if stage == "eval":
            assert evidence["evaluation"]["metrics"]["fold"] == 2
            return dict(report="Independent evaluation", tokens=1)
        if stage == "promotion":
            assert evidence["audit"]["verdict"] == "CLEAN"
            if self.cfg.get("unavailable"):
                raise RuntimeError("model unavailable")
            return dict(decision=self.cfg.get("decision", "promote" if evidence["eligible"] else "retain"),
                        reason="Measured paired gain and consistency across blocks", tokens=2)
        assert stage == "audit" and evidence["manifest"]
        return dict(report="Independent audit", verdict=self.cfg.get("audit", "CLEAN"), tokens=1)

    def execute(self, source, work, seconds, stage):
        if self.cfg.get("break_once") and stage == "development" and not (work / "break").exists():
            (work / "break").touch()
            raise KeyboardInterrupt
        if self.cfg.get("invalid") and stage == "development":
            return dict(status="invalid", reason="rejected by judge", gpu_seconds=1)
        score = .95 if source.read_text() == "trial-0002" else .45
        result = dict(status="valid", score=score, metrics={"fold": 3 if stage == "development" else 2},
                      gpu_seconds=min(seconds, 2))
        if stage == "evaluation" and "promotion_incumbent" in self.cfg:
            result["comparison"] = {"incumbent": self.cfg.get("compare_to", "A"), "gain": self.cfg.get("gain", .1)}
        return result

    def audit_evidence(self, directory, state):
        return {"attempts": len(state["attempts"])}

    def recover(self, work):
        (work / "recovered").touch()

    def replicate(self, nodes, budget, deadline):
        chosen = next(node for node in nodes if node["id"] == "B")
        return {"selected": chosen["id"], "sha256": chosen["sha256"], "gpu_seconds": budget}
