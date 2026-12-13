"""How the batch-read variant (toolcache v4, harnesses/pi-toolcache-batch/) was used, from its runs' transcripts and the
log its server leaves in the workspace (.toolcache_log.jsonl, one line per read call: the paths asked, the files
returned, those answered with a [cached] note, the blocks pointed back to, and the characters returned and saved).

make_numbers.py calls write() and it writes batch.tex beside it: for the variant and, for comparison, the base on each
model the variant ran on (macro names as \\Batch<Harness><Model><Key>, e.g. \\BatchPiToolcacheBatchGeminiThreeOneFlashLiteCachedNotes):

  * Runs, and Logs, the runs whose server left its log;
  * ReadCalls, Files, CachedNotes, Blocks and SavedChars, per run, from the logs (the variant only);
  * FirstBatch, the percent of runs whose first tool call was one read of the working directory (".", or its path) and
    FirstSkill, of those whose first tool call read the skill's SKILL.md (with the variant's read or with pi's own);
  * per run, the calls of each tool (Read, Bash, Write, Edit, and McpToolcacheRead), from the transcripts;
  * SetupChars, the characters of the setup sent with every model call: the system prompt as the harness sent it and
    the tool definitions, from the transcript's first entries;
  * ToolTurns and ReadTurns, per run, the model calls that made tool calls and those whose tool calls only read: a read
    tool, or a command that runs no program and writes nothing (ls, cat, head, find, wc, echo, grep and the like).
"""

import json
import re
from pathlib import Path
from statistics import mean

import repeats

HERE = Path(__file__).resolve().parent
TOOLS = ["read", "bash", "write", "edit", "mcp__toolcache__read"]
# A command that runs a program or writes: what makes a turn more than reading.
COMPUTES = re.compile(r"python|node|perl|ruby|awk|\bjq\b|\bbc\b|<<|>|\bsed\s+-i|\btee\b")
WORKSPACE = re.compile(r"Current working directory: (\S+)")


def setup_chars(folder: Path) -> int | None:
    """The characters of the system prompt the harness sent (its own version if it changed the benchmark's) and of the
    tool definitions, as the transcript's setup entries hold them; None when it holds no tool definitions."""
    entries = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["entries"]
    first = {}
    for entry in entries:
        if entry["type"] in ("system_prompt", "system_prompt_modified_by_harness", "tool_definitions") and entry["type"] not in first:
            first[entry["type"]] = entry["content"] if isinstance(entry["content"], str) else json.dumps(entry["content"])
    if "tool_definitions" not in first:
        return None
    return len(first.get("system_prompt_modified_by_harness", first.get("system_prompt", ""))) + len(first["tool_definitions"])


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


def turns(calls: list[dict]) -> tuple[int, int]:
    """The model calls that made tool calls, and those whose tool calls only read."""
    by_turn: dict[int, list[dict]] = {}
    for call in calls:
        by_turn.setdefault(call["model_call"] if call["model_call"] is not None else -len(by_turn) - 1, []).append(call)

    def reads(call: dict) -> bool:
        what = repeats.kind(call["name"])
        return what == "read" or (what == "run" and COMPUTES.search(repeats.command_of(call["arguments"]) or "") is None)

    return len(by_turn), sum(all(reads(call) for call in made) for made in by_turn.values())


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
        "setup": setup_chars(folder),
    }
    found["tool_turns"], found["read_turns"] = turns(calls)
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
                "SetupChars": f"{mean(sized):,.0f}" if (sized := [r["setup"] for r in runs if r["setup"] is not None]) else "--",
                "ToolTurns": f"{mean(r['tool_turns'] for r in runs):.2f}" if runs else "--",
                "ReadTurns": f"{mean(r['read_turns'] for r in runs):.2f}" if runs else "--",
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
