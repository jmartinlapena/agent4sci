"""Autonomous selection of the effective champion after independent scoring and audit."""
import subprocess
from datetime import datetime, timezone

from agent4sci.era import atomic, digest, finite, load, program_file, write


PROMPT = (
    "Decide whether to promote the frozen candidate or retain the incumbent. Use the independent "
    "judge's paired comparison, the development results and the audit. Strict improvement on both "
    "protocols and a clean audit are necessary for promotion. If eligible, use the magnitude, "
    "uncertainty and consistency of the effect to make the scientific decision. An inconclusive "
    "advantage can justify retaining the incumbent. Give a reason tied to the measured evidence."
)


def decide(backend):
    state, directory = backend.state, backend.directory
    receipt = directory / "promotion.json"
    champion = directory / "champion/solution.py"
    frozen = state["frozen"]
    incumbent = state["nodes"][backend.cfg["promotion_incumbent"]]
    evaluation = directory / "stages/eval/measurement.json"
    audit = directory / "stages/audit/model-result.json"
    if digest((directory / "best_checkpoints/solution.py").read_bytes()) != frozen["sha256"]:
        raise ValueError("Frozen candidate changed before promotion")
    hashes = {"evaluation_sha256": digest(evaluation.read_bytes()), "audit_sha256": digest(audit.read_bytes())}
    if state["stages"].get("promotion") == "done":
        saved = load(receipt)
        if (digest(receipt.read_bytes()) != state["promotion"]["receipt_sha256"] or
                digest(champion.read_bytes()) != saved["selected"]["sha256"] or
                any(saved[k] != v for k, v in hashes.items())):
            raise ValueError("Completed promotion or its evidence changed")
        return saved

    measurement = load(evaluation)
    development_gain = frozen["score"] - incumbent["score"]
    comparison = measurement.get("comparison")
    if not isinstance(comparison, dict):
        comparison = {}
    gain = comparison.get("gain")
    clean = state.get("audit") == load(audit).get("verdict") == "CLEAN"
    paired = measurement.get("status") == "valid" and comparison.get("incumbent") == incumbent["id"]
    if paired:
        try:
            finite(gain)
        except ValueError:
            paired = False
    eligible = clean and paired and frozen["id"] != incumbent["id"] and development_gain > 0 and gain > 0
    context = {"incumbent": {k: incumbent[k] for k in ("id", "sha256", "score", "metrics")},
               "frozen": frozen, "development_gain": development_gain, "eligible": eligible,
               "evaluation": measurement, "audit": load(audit), "evaluation_report": load(directory / "stages/eval/model-result.json")}
    answer, decision, origin = {}, "retain", "supervisor"
    if not clean:
        reason = "The independent audit did not clear the candidate."
    elif not paired:
        reason = "A valid paired independent comparison against the configured incumbent is missing."
    else:
        work = directory / "stages/promotion"
        work.mkdir(parents=True, exist_ok=True)
        try:
            answer = backend.model("promotion", PROMPT, context, work)
            requested, reason = answer.get("decision"), answer.get("reason")
            if requested not in ("retain", "promote") or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Decision role returned an incomplete judgement")
            if requested == "promote" and not eligible:
                reason = "The requested promotion lacks a strict gain on both protocols. Agent rationale: " + reason
            else:
                decision, origin = requested, "agent"
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            reason = f"The decision role was unavailable. The incumbent is retained. {error}"

    selected = state["nodes"][frozen["id"]] if decision == "promote" else incumbent
    atomic(champion, program_file(directory, selected).encode())
    record = {**hashes, "utc": datetime.now(timezone.utc).isoformat(), "decision": decision, "origin": origin,
              "requested": answer.get("decision"), "reason": reason, "eligible": eligible,
              "candidate": frozen, "incumbent": context["incumbent"], "selected": {k: selected[k] for k in ("id", "sha256", "source")},
              "champion_source": "champion/solution.py", "development_gain": development_gain,
              "confirmation_gain": gain if paired else None, "audit": state.get("audit")}
    write(receipt, record)
    state["promotion"] = {"decision": decision, "selected": selected["id"], "receipt_sha256": digest(receipt.read_bytes())}
    state["tokens_reported"] += answer.get("tokens") or 0
    state["stages"]["promotion"] = "done"
    state["status"] = "completed" if clean and paired and origin == "agent" else "quarantined"
    backend.save()
    return record
