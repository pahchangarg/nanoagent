"""The repeat analysis of report sections 7 and 8: every tool call of the base harness's and the cache variant's runs,
sorted into the abstract's four buckets, and the cache's own audit.

    uv run --with matplotlib reports/pp63/make_numbers.py    (writes these too)

Each run's calls come from its transcript.json, the benchmark's normalized view of what every harness did. Within a run,
a tool call is
  * first: no earlier call of the same tool has the same key or a near one;
  * an exact repeat: an earlier call of the same tool had the same arguments;
  * a normalized repeat: the same arguments once normalized as harnesses/pi-toolcache/toolcache_server.py normalizes
    them (its own functions: a read's resolved path and default span, a command's unquoted spacing);
  * near: an earlier call of the same tool is within NEAR_BITS bits of SimHash (the server's own simhash).
An exact or normalized repeat is reducible when a cache would have been right to answer it: its output equals the
earlier call's, and it is neither a write or edit nor a command that may write (a redirection to a file, tee, rm, mv, cp,
mkdir, touch, sed -i, an install); any other repeat is legitimate. A cache-variant call answered "[cached]" is a served
reducible repeat. The abstract's metric is reducible repeats executed (not served) per run, base against variant.

The variant's server log (workspace/.toolcache_log.jsonl, written when the run ends) gives the audit of every cached
answer: the call run again and its output compared, so a difference is a false serve. Near repeats are never served;
for every near pair in either harness's runs, whether the two outputs differ says how often serving near repeats within
a given number of bits would have been wrong.

Runs of the variant's earlier versions (make_numbers.runs keeps them apart) are only counted, with the calls they
answered from the cache.

It writes, beside it, repeats.tex (a macro for every number and two tables) and repeats_plot.pdf.
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()
CACHED = re.compile(r"\[cached\] Unchanged: same result as toolcache call (\d+) above\.")
# A command that may write a file: a redirection to anything but /dev/null, or a command that writes by nature.
WRITES = re.compile(r"(?<![-=<>&\d])>>?\s*(?!/dev/null)[\w./~\"'$]|\b(tee|rm|mv|cp|mkdir|touch|chmod|ln|git)\b|\bsed\s+-i|\b(pip3?|npm|uv)\s+(install|add|sync)\b|write_text\(|open\([^)]*['\"][wax]")
WORKSPACE = re.compile(r"Current working directory: (\S+)")
THRESHOLDS = [0, 4, 8, 12, 16, 20]


def _server():
    """harnesses/pi-toolcache/toolcache_server.py as a module, for its normalization and SimHash."""
    spec = importlib.util.spec_from_file_location("toolcache_server", ROOT / "harnesses" / "pi-toolcache" / "toolcache_server.py")
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True  # no __pycache__ in the harness's folder
    spec.loader.exec_module(module)
    return module


SERVER = _server()


def kind(name: str) -> str:
    """read, run, write or other, for a harness's own tool or the cache's."""
    base = name.rsplit("__", 1)[-1] if name.startswith("mcp__") else name
    return {"read": "read", "run": "run", "bash": "run", "write": "write", "edit": "write"}.get(base.lower(), "other")


def calls_of(folder: Path) -> tuple[list[dict], str | None]:
    """The run's tool calls in the order the model made them, each {name, arguments, output}, and its workspace path."""
    entries = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))["entries"]
    workspace = None
    calls: dict[str, dict] = {}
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
            calls[entry["tool_call_id"]] = {"name": entry["content"]["name"], "arguments": arguments if isinstance(arguments, dict) else {"value": arguments}, "output": None}
        elif entry["type"] == "tool_result" and entry.get("tool_call_id") in calls:
            content = entry["content"]
            calls[entry["tool_call_id"]]["output"] = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
    return list(calls.values()), workspace


def keys(name: str, arguments: dict, workspace: str | None) -> tuple[str, str, str]:
    """The call's exact key, its normalized key and the text its SimHash is taken over, as the server takes them."""
    exact = json.dumps([name, {k: v for k, v in arguments.items() if k != "fresh"}], sort_keys=True)
    what = kind(name)
    if what == "read" and "path" in arguments:
        path = os.path.normpath(os.path.join(workspace or "", str(arguments["path"])))
        start, count = SERVER.read_span(arguments)
        shown = os.path.relpath(path, workspace) if workspace and path.startswith(workspace) else path
        return exact, json.dumps([name, path, start, count]), f"read {shown} {start} {count}"
    if what == "run" and "command" in arguments:
        normal = SERVER.normal_command(str(arguments["command"]))
        return exact, json.dumps([name, normal]), f"run {normal}"
    text = json.dumps(arguments, sort_keys=True)
    return exact, json.dumps([name, text]), f"{name} {text}"


def classify(calls: list[dict], workspace: str | None) -> list[dict]:
    """Each call's bucket; for a repeat whether it is reducible, for a near call its bits and whether its output differs."""
    seen: list[dict] = []
    rows = []
    for call in calls:
        exact, key, text = keys(call["name"], call["arguments"], workspace)
        output = call["output"] or ""
        served = kind(call["name"]) in ("read", "run") and call["name"].startswith("mcp__") and CACHED.fullmatch(output.strip()) is not None
        value = SERVER.simhash(text)
        row = {"tool": call["name"], "native": not call["name"].startswith("mcp__"), "served": served, "chars": len(output)}
        same_key = [other for other in seen if other["key"] == key]
        if same_key:
            earlier = same_key[-1]
            writer = kind(call["name"]) == "write" or (kind(call["name"]) == "run" and WRITES.search(str(call["arguments"].get("command", ""))) is not None)
            row.update(
                bucket="exact" if any(other["exact"] == exact for other in same_key) else "normalized",
                reducible=served or (output == earlier["output"] and not writer),
                repeated_chars=len(earlier["output"]),
            )
            effective = earlier["output"] if served else output
        else:
            near = min(((bin(other["simhash"] ^ value).count("1"), -i) for i, other in enumerate(seen) if other["name"] == call["name"]), default=None)
            if near is not None and near[0] <= SERVER.NEAR_BITS:
                row.update(bucket="near", bits=near[0], differs=output != seen[-near[1]]["output"])
            else:
                row["bucket"] = "first"
            effective = output
        seen.append({"name": call["name"], "key": key, "exact": exact, "simhash": value, "output": effective})
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict[str, float]:
    repeats = [r for r in rows if r["bucket"] in ("exact", "normalized")]
    executed = [r for r in repeats if r["reducible"] and not r["served"]]
    return {
        "calls": len(rows),
        "native": sum(r["native"] for r in rows),
        "first": sum(r["bucket"] == "first" for r in rows),
        "exact": sum(r["bucket"] == "exact" for r in rows),
        "normalized": sum(r["bucket"] == "normalized" for r in rows),
        "near": sum(r["bucket"] == "near" for r in rows),
        "reducible": sum(r["reducible"] for r in repeats),
        "legitimate": sum(not r["reducible"] for r in repeats),
        "served": sum(r["served"] for r in rows),
        "executed": len(executed),
        "executed_chars": sum(r["chars"] for r in executed),
        "served_chars": sum(r["repeated_chars"] for r in repeats if r["served"]),
    }


def log_of(folder: Path) -> list[dict] | None:
    path = folder / "workspace" / ".toolcache_log.jsonl"
    if not path.is_file():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def macro(*parts: str) -> str:
    words = re.split(r"[^A-Za-z]+", re.sub(r"\d", lambda d: f" {DIGITS[int(d.group())]} ", " ".join(parts)))
    return "".join(word[:1].upper() + word[1:] for word in words)


def tex(text: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", text)


def percent(part: float, whole: float) -> str:
    return f"{100 * part / whole:.0f}" if whole else "--"


def analyse(tasks: list[str], model: str, base: str, variant: str, grouped: dict) -> dict:
    """Per task and harness the per-run summaries; the variant's audits; every near pair's bits and whether it differs."""
    per: dict[tuple[str, str], list[dict]] = {}
    near: list[tuple[int, bool]] = []
    audits = {"same": 0, "differs": 0, "skipped": 0, "missing": 0}
    logs = 0
    for task in tasks:
        for harness in (base, variant):
            per[task, harness] = []
            for result in grouped[task, harness, model]:
                folder = Path(result["_folder"])
                rows = classify(*calls_of(folder))
                per[task, harness].append(summary(rows))
                near += [(r["bits"], r["differs"]) for r in rows if r["bucket"] == "near"]
                if harness == variant and (records := log_of(folder)) is not None:
                    logs += 1
                    for record in records:
                        if record.get("served"):
                            audits[record.get("audit", "missing")] = audits.get(record.get("audit", "missing"), 0) + 1
    return {"per": per, "near": near, "audits": audits, "logs": logs}


def mean_of(summaries: list[dict], key: str) -> float:
    return mean(s[key] for s in summaries) if summaries else 0.0


def write(tasks: list[str], model: str, base: str, variant: str, grouped: dict, older: list[dict] = ()) -> None:
    found = analyse(tasks, model, base, variant, grouped)
    per, near, audits = found["per"], found["near"], found["audits"]
    every = {harness: [s for task in tasks for s in per[task, harness]] for harness in (base, variant)}
    lines = []
    for harness, name in ((base, "Base"), (variant, "Cache")):
        runs = every[harness]
        values = {
            "Runs": len(runs),
            "Calls": f"{mean_of(runs, 'calls'):.1f}",
            "Repeats": f"{mean_of(runs, 'exact') + mean_of(runs, 'normalized'):.2f}",
            "Exact": f"{mean_of(runs, 'exact'):.2f}",
            "Normalized": f"{mean_of(runs, 'normalized'):.2f}",
            "Near": f"{mean_of(runs, 'near'):.2f}",
            "Reducible": f"{mean_of(runs, 'reducible'):.2f}",
            "Legitimate": f"{mean_of(runs, 'legitimate'):.2f}",
            "Executed": f"{mean_of(runs, 'executed'):.2f}",
            "Served": f"{mean_of(runs, 'served'):.2f}",
            "ServedTotal": sum(s["served"] for s in runs),
            "ExecutedChars": f"{mean_of(runs, 'executed_chars'):,.0f}",
            "NativeShare": percent(sum(s["native"] for s in runs), sum(s["calls"] for s in runs)),
            "HitRate": percent(sum(s["served"] for s in runs), sum(s["calls"] - s["native"] for s in runs)),
        }
        lines += [f"\\newcommand{{\\{macro('Rep', name, key)}}}{{{value}}}" for key, value in values.items()]
    base_executed, cache_executed = mean_of(every[base], "executed"), mean_of(every[variant], "executed")
    audited = audits["same"] + audits["differs"]
    lines += [
        f"\\newcommand{{\\RepExecutedDrop}}{{{percent(base_executed - cache_executed, base_executed)}}}",
        f"\\newcommand{{\\RepServedChars}}{{{mean_of(every[variant], 'served_chars'):,.0f}}}",
        f"\\newcommand{{\\RepLogs}}{{{found['logs']}}}",
        f"\\newcommand{{\\RepAudited}}{{{audited}}}",
        f"\\newcommand{{\\RepAuditSame}}{{{audits['same']}}}",
        f"\\newcommand{{\\RepAuditDiffers}}{{{audits['differs']}}}",
        f"\\newcommand{{\\RepAuditSkipped}}{{{audits['skipped'] + audits['missing']}}}",
        f"\\newcommand{{\\RepFalseServeRate}}{{{percent(audits['differs'], audited)}}}",
        f"\\newcommand{{\\RepNearPairs}}{{{len(near)}}}",
        f"\\newcommand{{\\RepNearDiffer}}{{{percent(sum(d for _, d in near), len(near))}}}",
    ]
    lines += older_versions([r for r in older if r["run"]["harness"] == variant and r["run"]["model"] == model])
    rows = []
    for task in tasks:
        for harness in (base, variant):
            runs = per[task, harness]
            rows.append(
                f"{tex(task) if harness == base else ''} & \\texttt{{{tex(harness)}}} & {mean_of(runs, 'calls'):.1f} & {mean_of(runs, 'exact'):.2f} & "
                f"{mean_of(runs, 'normalized'):.2f} & {mean_of(runs, 'near'):.2f} & {mean_of(runs, 'legitimate'):.2f} & "
                f"{mean_of(runs, 'executed'):.2f} & {mean_of(runs, 'served'):.2f} \\\\"
            )
    buckets = [
        "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llrrrrrrr}\\toprule",
        " & & & \\multicolumn{3}{c}{Repeats and near repeats} & & \\multicolumn{2}{c}{Reducible repeats} \\\\\\cmidrule(lr){4-6}\\cmidrule(lr){8-9}",
        "Task & Harness & Calls & Exact & Normalized & Near & Legitimate & Executed & Served \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{center}",
    ]
    curve = [f"{k} & {sum(b <= k for b, _ in near)} & {percent(sum(d for b, d in near if b <= k), sum(b <= k for b, _ in near))} \\\\" for k in THRESHOLDS]
    near_table = [
        "\\begin{center}\\small",
        "\\begin{tabular}{rrr}\\toprule",
        "SimHash bits at most & Near pairs & Outputs differ (\\%) \\\\\\midrule",
        *curve,
        "\\bottomrule\\end{tabular}\\end{center}",
    ]
    lines += ["\\newcommand{\\RepBucketTable}{" + "\n".join(buckets) + "}", "\\newcommand{\\RepNearTable}{" + "\n".join(near_table) + "}"]
    (HERE / "repeats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(tasks, base, variant, per)


def older_versions(old: list[dict]) -> list[str]:
    """The variant's earlier versions, in the order they first ran (\\RepOldOne..., \\RepOldTwo...), and all of them
    (\\RepOld...): runs, calls answered from the cache, cache calls that hit the server's own command timeout, and runs
    that ended in an error (such as the benchmark's time limit)."""

    def stats(made: list[dict]) -> dict[str, int]:
        calls = [calls_of(Path(r["_folder"])) for r in made]
        return {
            "Runs": len(made),
            "Tasks": len({r["run"]["task"] for r in made}),
            "Served": sum(summary(classify(*found))["served"] for found in calls),
            "TimedOut": sum((c["output"] or "").startswith("error: timed out after") for found, _ in calls for c in found if c["name"].startswith("mcp__")),
            "Errors": sum(r["result"]["error"] is not None for r in made),
        }

    versions = sorted({r["run"]["harness_version"] for r in old}, key=lambda v: min(r["run"]["started_at"] for r in old if r["run"]["harness_version"] == v))
    groups = [("", old)] + [(DIGITS[i], [r for r in old if r["run"]["harness_version"] == v]) for i, v in enumerate(versions, 1)]
    lines = [f"\\newcommand{{\\RepOldVersions}}{{{len(versions)}}}"]
    for name, made in groups:
        lines += [f"\\newcommand{{\\{macro('Rep', 'Old', name, key)}}}{{{value}}}" for key, value in stats(made).items()]
    return lines


def plot(tasks: list[str], base: str, variant: str, per: dict) -> None:
    """Reducible repeats per run by task: executed by the base, executed and served by the variant."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3))
    xs = range(len(tasks))
    base_executed = [mean_of(per[t, base], "executed") for t in tasks]
    cache_executed = [mean_of(per[t, variant], "executed") for t in tasks]
    cache_served = [mean_of(per[t, variant], "served") for t in tasks]
    ax.bar([x - 0.2 for x in xs], base_executed, 0.4, label=f"{base}: executed")
    ax.bar([x + 0.2 for x in xs], cache_executed, 0.4, label=f"{variant}: executed")
    ax.bar([x + 0.2 for x in xs], cache_served, 0.4, bottom=cache_executed, label=f"{variant}: served [cached]", hatch="//", fill=False)
    ax.set_ylabel("Reducible repeats per run")
    ax.set_xticks(list(xs), tasks, rotation=15, ha="right", fontsize=8)
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "repeats_plot.pdf", bbox_inches="tight")
