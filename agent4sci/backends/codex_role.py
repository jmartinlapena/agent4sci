"""Fresh, tool-free Codex roles. Candidate code runs in a separate benchmark worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from agent4sci.era import atomic, digest, load, write


def codex_role(stage, model, text, schema, work, seconds, effort="medium"):
    work.mkdir(parents=True, exist_ok=True)
    write(work / "schema.json", schema)
    atomic(work / "prompt.txt", text.encode())
    cli = shutil.which("codex") or str(Path.home() / ".local/bin/codex")
    cmd = ["timeout", "--kill-after=5s", str(seconds), cli, "exec", "--ignore-user-config", "--ignore-rules",
           "--skip-git-repo-check", "--ephemeral", "-c", 'default_permissions="scientist"',
           "-c", 'permissions.scientist.filesystem={":minimal"="read",":workspace_roots"="read"}',
           "-c", "permissions.scientist.network.enabled=false", "-c", 'approval_policy="never"',
           "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{effort}"', "--model", model]
    for tool in ("shell_tool", "unified_exec", "apps", "plugins", "view_image", "multi_agent", "multi_agent_v2"):
        cmd.extend(["--disable", tool])
    cmd += ["--output-schema", "schema.json", "--json", "-o", "response.json", "-"]
    write(work / "model-call.json", {"stage": stage, "model": model, "effort": effort, "limit_s": seconds,
          "prompt_sha256": digest(text.encode()), "started": time.time()})
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CODEX_API_KEY")}
    with (work / "events.jsonl").open("wb") as stream, (work / "model.stderr").open("wb") as err:
        cp = subprocess.run(cmd, cwd=work, env=env, input=text.encode(), stdout=stream, stderr=err, timeout=seconds + 15)
    if cp.returncode:
        raise RuntimeError(f"Codex {stage} exited with {cp.returncode}")
    result = load(work / "response.json")
    if set(result) != set(schema["required"]):
        raise ValueError("Agent response does not match the requested stage")
    usage = [e["usage"] for line in (work / "events.jsonl").read_text(encoding="utf-8").splitlines()
             if (e := json.loads(line)).get("type") == "turn.completed" and e.get("usage")]
    result["tokens"] = sum(u["input_tokens"] + u["output_tokens"] for u in usage) if usage else None
    return result
