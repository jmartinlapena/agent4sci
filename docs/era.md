# ERA search in the Agent4Sci pipeline

`agent4sci run --era campaign.json --out runs --skills` uses the existing hill-climb, wrap-up, evaluation and audit stages. The ERA backend replaces the linear research session with a persistent search tree. The original Docker runner remains available through the normal `run --project` and `run --image` entry points.

The original Flat UCB Tree Search ranks measured solutions by reward, adds a visit-dependent exploration bonus, expands the highest-priority program and propagates the visit to its ancestors. This fork uses the same uniform-prior PUCT rule and gives tied scores their average rank. The operator can seed a whole measured tree, reserve exploration turns and supply another family's program as research context. Each new program has one primary parent. A lower-scoring program and its descendants remain eligible. By default, the search freezes the program with the highest observed reward. [ERA reference implementation](https://github.com/google-research/era/blob/012c2d3957a3a6a249af2bbeeae53bbbd2182558/implementation/futs.py) · [Research paper](https://arxiv.org/abs/2509.06503)

## Campaign specification

The JSON file supplies the campaign name, project, image, model presets, trusted adapter and budgets. The name identifies a resumable run under the output directory. Changing the specification, adapter, declared resources, search implementation or enabled skill text requires a fresh run name. A dry run constructs the stages. A regular invocation obtains an exclusive lock.

```json
{
  "name": "experiment-01",
  "project": "My benchmark",
  "image": "my-frozen-image",
  "model": "gpt-6.2-astra",
  "review_model": "gpt-6.2-astra",
  "adapter": "benchmark.py",
  "resources": ["task.md"],
  "iterations": 4,
  "gpu_seconds": 3600,
  "trial_seconds": 720,
  "evaluation_seconds": 720,
  "model_seconds": 360,
  "model_calls": 8,
  "wall_seconds": 9000,
  "c_puct": 1.0,
  "explore_every": 2,
  "peer_context": 1
}
```

Higher scores must mean better solutions under one comparable development protocol. For example, an adapter can use one minus a bounded official penalty. Every `explore_every` turns the selector chooses a node with the fewest direct expansions, then the fewest propagated visits. Other turns use FUTS. Candidate IDs, ranks, visits, PUCT priorities, selection reasons, hypotheses, code hashes and all failed attempts are recorded in `tree.json`. `trials.csv` is suitable for subsequent analysis. The GPU cap includes a reserve for evaluating the frozen candidate. Every model dispatch is charged before it starts. Reported tokens are recorded as usage. The enforced limits are GPU time, wall time, model calls, per-call time and trial count.

An optional `valid_target` stops generation after that many valid new trials. The cap `iterations` covers all proposals, including duplicates and failures. Measured starting programs count as seeds. An optional `replication_seconds` reserves part of the total GPU budget for finalist replication before freezing. The backend reserves wall time for replication, independent evaluation and the remaining model calls.

## Trusted benchmark adapter

The operator supplies a Python module defining `Driver(config, run_directory, adapter_directory)`. Keep this module and the protected judge outside the candidate's writable directories. The adapter implements these operations.

| Method | Contract |
| --- | --- |
| `seeds()` | Yield measured solutions in parent-first order. Each supplies `id`, `parent` or null, `family`, full executable `program`, finite `score` and `metrics`. Verify common protocol and artifact provenance. |
| `agent(stage, prompt, evidence, work, seconds)` | Run an isolated role. Hill-climb returns `family`, `hypothesis`, `prediction`, `discard` and `program`. Wrap-up returns `summary` and `methodology`. The evaluator returns `report`. The auditor returns `report` and a structured `verdict`. Include `tokens` when measured. |
| `execute(source, work, seconds, stage)` | Run the candidate within the benchmark sandbox. A private evaluator returns `status="valid"`, finite `score`, `metrics` and `gpu_seconds`. For an unsuccessful attempt return a reason and measured GPU usage. Development and frozen evaluation receive independently staged inputs. |
| `recover(work)` | Reconcile only the worker owned by this attempt. A durable, validated result may be restored as `measurement.json`. An interrupted trial without a receipt conservatively consumes its reservation. An ambiguous final evaluation requires inspection. |
| `audit_evidence(directory, state)` | Verify measured artifacts and return the evidence available to the independent auditor. Keep private labels, credentials and held-out examples inside the evaluator boundary. |

When `replication_seconds` is set, the adapter also implements `replicate(nodes, budget, deadline)`. It receives eligible measured nodes, its GPU allowance in seconds and a Unix wall-clock deadline. Persist the shortlist and individual receipts so a resumed selection can reuse completed work. Return `selected` (an eligible node ID), its `sha256` and the total `gpu_seconds` used. The backend verifies the ID, hash and charge, archives the receipt in `tree.json` and freezes that program for independent evaluation.

`agent4sci.backends.codex_role.codex_role` implements a schema-constrained, tool-free Codex role under an authenticated Linux account. The benchmark owns execution and may expose its full scientific programming interface inside a container. With `--skills`, the research role receives the packaged research, experiment and checklist materials. An adapter can add approved literature, data conventions and task-specific instructions. The search engine records the other programs supplied as context.

The four stage outputs are `SUMMARY.md`, `METHODOLOGY.md`, `EVAL_RESULTS.md` and `AUDIT_RESULTS.md`. For campaigns configured for human review, a successful audit leaves the decision with the operator. The evaluator's numeric receipt and the per-attempt artifacts remain available independently of the model's written reports. Use `agent4sci watch runs/experiment-01` to inspect progress and run the original command to resume.

## Autonomous promotion

For a continuation, the adapter can import measured prior programs as seeds with their original development rewards and ancestry. Set `confirm_new_or_incumbent` to `true` to use these programs for search and select the current incumbent or a newly measured trial for independent confirmation. The complete historical tree stays available to the selector.

Set `"promotion_incumbent": "A"` to name a measured starting solution. The supervisor reserves four closing calls, including a fresh decision role after evaluation and audit. For paired independent evaluation, the trusted adapter attaches `"comparison": {"incumbent": "A", "gain": 0.02}` to its valid receipt. Positive gain means improvement over the named incumbent on the same held-out observations. The `promotion` role returns `decision` (`promote` or `retain`) and a scientific `reason`.

A candidate qualifies after a strict development gain, a strict paired confirmation gain and a clean audit. The agent weighs effect size, uncertainty and consistency. It may retain the incumbent even when the candidate qualifies. An inconclusive audit, unusable evidence or an unavailable decision role preserves the incumbent and marks the campaign as quarantined. `champion/solution.py` contains the effective selected program. `promotion.json` records the measured gains, rationale, selected program and evidence hashes. Resuming verifies those artifacts and reuses the recorded decision. All branches remain available.

Run `python -m pytest` for the upstream suite and the ERA integration checks, including revisiting a weaker branch, independent evaluation, an interrupted GPU attempt, concurrent supervisors, exact duplicates, exhausted budgets, artifact changes and a compromised audit. [Executable test adapter](../tests/era_fixture.py)

For campaigns configured for human review, use `agent4sci review runs/experiment-01 --decision defer --reason "repeat in another region"`. The supported decisions are `defer`, `archive` and `promote`. The command retains the decision history with the frozen program hash and the independent measurement hash. Promotion requires a clean audit.
