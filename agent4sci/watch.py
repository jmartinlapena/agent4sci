"""`agent4sci watch <run-dir>`: snapshot of a run's progress.

Shows which stage artifacts exist and tails the newest log. For a live feed,
`tail -f <run-dir>/hillclimb.log` works too.
"""
from pathlib import Path
import json

from rich.console import Console

_ARTIFACTS = ["SUMMARY.md", "METHODOLOGY.md", "EVAL_RESULTS.md", "AUDIT_RESULTS.md"]


def cmd_watch(run_dir: str, tail: int = 40) -> int:
    d = Path(run_dir)
    if not d.exists():
        raise SystemExit(f"run directory not found: {d}")

    c = Console()
    c.print(f"[bold]{d}[/bold]")
    if (d / "tree.json").is_file():
        tree = json.loads((d / "tree.json").read_bytes())
        c.print(f"  ERA: {tree['status']} | {len(tree['attempts'])} attempts | "
                f"{tree['gpu_seconds']:.1f} GPU seconds | {tree['model_calls']} model calls")
        if tree["attempts"]:
            last = tree["attempts"][-1]
            c.print(f"  {last['id']} from {last['parent']}: {last['status']} ({last['selection']})")
        if tree.get("promotion"):
            result = json.loads((d / "promotion.json").read_bytes())
            c.print(f"  {result['decision']} | champion {result['selected']['id']} | {result['reason']}", markup=False)
        if (d / "human-decisions.json").is_file():
            decision = json.loads((d / "human-decisions.json").read_bytes())[-1]
            c.print(f"  human review: {decision['decision']} — {decision['reason']}", markup=False)
    for name in _ARTIFACTS:
        present = (d / name).exists()
        mark = "[green]✓[/green]" if present else "[dim]·[/dim]"
        c.print(f"  {mark} {name}")

    logs = [p for p in d.glob("*.log") if p.is_file()]
    if logs:
        newest = max(logs, key=lambda p: p.stat().st_mtime)
        c.rule(f"tail {newest.name} (last {tail} lines)")
        lines = newest.read_text(errors="replace").splitlines()[-tail:]
        c.print("\n".join(lines) if lines else "[dim](empty)[/dim]")
    else:
        c.print("[dim]no logs yet[/dim]")
    return 0
