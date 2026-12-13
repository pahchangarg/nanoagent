"""How the batch-read variant (toolcache v4, harnesses/pi-toolcache-batch/) was used, from its runs' transcripts and the
log its server leaves in the workspace (.toolcache_log.jsonl, one line per read call: the paths asked, the files
returned, those answered with a [cached] note, the blocks pointed back to, and the characters returned and saved).

make_numbers.py calls write() and it writes batch.tex beside it: for the variant and, for comparison, the base on each
model the variant ran on (macro names as \\Batch<Harness><Model><Key>, e.g. \\BatchPiToolcacheBatchGeminiThreeOneFlashLiteCachedNotes):

  * Runs, and Logs, the runs whose server left its log;
  * ReadCalls, Files, CachedNotes, Blocks and SavedChars, per run, from the logs (the variant only);
  * FirstBatch, the percent of runs whose first tool call was one read of the working directory (".", or its path) and
    FirstSkill, of those whose first tool call read the skill's SKILL.md (with the variant's read or with pi's own);
  * per run, the calls of each tool (Read, Bash, Write, Edit, and McpToolcacheRead), from the transcripts.
"""

import json
import re
from pathlib import Path
from statistics import mean

import repeats

HERE = Path(__file__).resolve().parent
TOOLS = ["read", "bash", "write", "edit", "mcp__toolcache__read"]
WORKSPACE = re.compile(r"Current working directory: (\S+)")


def first_call(folder: Path) -> tuple[str | None, dict, str | None]:
    """The run's first tool call (its name and arguments) and the run's working directory."""
    entries = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["entries"]
    workspace = None
    for entry in entries:
        if workspace is None and entry["type"].startswith("system_prompt") and isinstance(entry["content"], str):
            if found := WORKSPACE.search(entry["content"]):
                workspace = found.group(1)
        if entry["type"] == "assistant_tool_call":
            arguments = entry["content"].get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"text": arguments}
            return entry["content"]["name"], arguments if isinstance(arguments, dict) else {}, workspace
    return None, {}, workspace


def paths_of(arguments: dict) -> list[str]:
    paths = arguments.get("paths", arguments.get("path", []))
    if isinstance(paths, str):
        try:
            paths = json.loads(paths) if paths.lstrip().startswith("[") else [paths]
        except json.JSONDecodeError:
            paths = [paths]
    return [str(path) for path in paths] if isinstance(paths, list) else []


def run_summary(result: dict) -> dict:
    """One run's counts: its tool calls by name, how its first call read, and its server's log, if any."""
    folder = Path(result["_folder"])
    calls, _ = repeats.calls_of(folder)
    name, arguments, workspace = first_call(folder)
    paths = paths_of(arguments) if name == "mcp__toolcache__read" else []
    whole = {".", "./", workspace, (workspace or "") + "/"} - {None, "/"}
    skill = name in ("read", "mcp__toolcache__read") and any(path.endswith("SKILL.md") for path in [*paths, str(arguments.get("path", ""))])
    log = repeats.log_of(folder)
    found = {
        "tools": {tool: sum(call["name"] == tool for call in calls) for tool in TOOLS},
        "first_batch": any(path in whole for path in paths),
        "first_skill": skill,
        "log": log is not None,
    }
    for key in ("files", "cached", "blocks", "saved"):
        found[key] = sum(record.get(key, 0) for record in log or [])
    found["read_calls"] = len(log or [])
    return found


def write(tasks: list[str], base: str, variant: str, models: list[str], grouped: dict) -> None:
    lines = []
    for harness in (base, variant):
        for model in models:
            runs = [run_summary(r) for task in tasks for r in grouped[task, harness, model]]
            name = repeats.macro("Batch", harness, model.split("/")[-1])
            logged = [r for r in runs if r["log"]]
            values = {
                "Runs": str(len(runs)),
                "Logs": str(len(logged)),
                "FirstBatch": repeats.percent(sum(r["first_batch"] for r in runs), len(runs)),
                "FirstSkill": repeats.percent(sum(r["first_skill"] for r in runs), len(runs)),
            }
            if harness == variant:
                values |= {
                    "ReadCalls": f"{mean(r['read_calls'] for r in logged):.1f}" if logged else "--",
                    "Files": f"{mean(r['files'] for r in logged):.1f}" if logged else "--",
                    "CachedNotes": f"{mean(r['cached'] for r in logged):.2f}" if logged else "--",
                    "CachedNotesTotal": str(sum(r["cached"] for r in logged)),
                    "Blocks": f"{mean(r['blocks'] for r in logged):.2f}" if logged else "--",
                    "SavedChars": f"{mean(r['saved'] for r in logged):,.0f}" if logged else "--",
                }
            values |= {repeats.macro("Tool", tool): f"{mean(r['tools'][tool] for r in runs):.2f}" if runs else "--" for tool in TOOLS}
            lines += [f"\\newcommand{{\\{name}{key}}}{{{value}}}" for key, value in values.items()]
    (HERE / "batch.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
