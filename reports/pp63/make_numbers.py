"""The report's numbers, Task 0 tables and main figure, from the current runs in outputs/.

    uv run --with matplotlib reports/<NetID>/make_numbers.py

It reads report.yaml beside it (overrides as key=value after the script) and writes, beside it, numbers.tex (a macro for
every number the report states, and the two sweep commands), task0.tex (one table per task) and main_plot.pdf, and,
through repeats.py, the repeat analysis of the base harness against the variant (repeats.tex and repeats_plot.pdf) and
of every reference harness on every model (census.tex), and, through batch.py, how the batch-read variant was used
(batch.tex). A run
counts when it is of its task's current code and the benchmark's current version, as in ./run.sh view, and, for a variant
(a harness with a folder in harnesses/), of its current code too: a sweep starts a changed variant's runs afresh but leaves
the earlier ones in outputs/, where ./run.sh view still shows them; repeats.tex counts them apart. Every case of every
task needs at least one such run on every harness and model listed, a variant only on the models report.yaml gives it,
or the script fails naming the first missing one. A run that ended in an error (a 429 from the provider, say) is a
failure, with its error as the reason.
"""

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from omegaconf import MISSING
from slimconfig import Config, load_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(HERE))

import batch  # noqa: E402
import plugins  # noqa: E402
import repeats  # noqa: E402

DIGITS = "Zero One Two Three Four Five Six Seven Eight Nine".split()
# Categorical colors in a fixed order, one per harness as listed (adjacent pairs pass the colorblind and
# normal-vision separation checks on white); the tables carry every value the figures show.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NO_ANSWER = re.compile(r"no <answer>")


@dataclass
class ReportConfig(Config):
    tasks: list[str] = MISSING
    models: list[str] = MISSING
    harnesses: list[str] = MISSING
    # The harness the variant builds on and the variant, compared call by call in repeats.tex (repeats.py).
    base: str = "pi"
    variant: str = "pi-toolcache"
    # A second variant, the batch-read one (harnesses/pi-toolcache-batch/), compared with the base on each of
    # batch_models (the first model when empty), and whose use batch.tex reports; none when empty.
    batch: str = ""
    batch_models: list[str] = field(default_factory=list)


def macro(*parts: str) -> str:
    """A LaTeX macro name from names such as a harness's and a model's: letters only, digits spelled out."""
    words = re.split(r"[^A-Za-z]+", re.sub(r"\d", lambda d: f" {DIGITS[int(d.group())]} ", " ".join(parts)))
    return "".join(word[:1].upper() + word[1:] for word in words)


def tex(text: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", text).replace("<", r"\textless{}").replace(">", r"\textgreater{}")


def short(model: str) -> str:
    return model.split("/")[-1]


def variants_of(config: ReportConfig) -> dict[str, list[str]]:
    """Each variant and the models it ran on: the variant on the first model, and the batch variant on its models."""
    found = {config.variant: config.models[:1]}
    if config.batch:
        found[config.batch] = list(config.batch_models) or config.models[:1]
    return found


def models_of(config: ReportConfig, harness: str) -> list[str]:
    """The models a harness runs on in the report: every one listed, but a variant only those it ran on."""
    return list(variants_of(config).get(harness, config.models))


def comparisons(config: ReportConfig) -> list[tuple[str, str]]:
    """Each (variant, model) the report compares with the base on that model."""
    return [(variant, model) for variant, models in variants_of(config).items() for model in models]


def runs(config: ReportConfig) -> tuple[dict[tuple[str, str, str], list[dict]], list[dict]]:
    """Each (task, harness, model)'s current runs, failing unless every case of the task has one; and the runs of earlier
    versions of a variant (a harness with a folder in harnesses/, whose runs' harness_version ends in +<its code hash>,
    run.harness_version), which are not counted with the current ones."""
    version = plugins.benchmark_version()
    hashes = {task: plugins.task_code_hash(task) for task in config.tasks}
    variants = {harness: plugins.code_hash(ROOT / "harnesses" / harness) for harness in config.harnesses if (ROOT / "harnesses" / harness).is_dir()}
    found: dict[tuple[str, str, str, str], list[dict]] = {}
    older: list[dict] = []
    for path in sorted((ROOT / "outputs").glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        run = result["run"]
        if run["benchmark_version"] == version and hashes.get(run["task"]) == run["task_code_hash"]:
            result["_folder"] = str(path.parent)
            if run["harness"] in variants and not run["harness_version"].endswith("+" + variants[run["harness"]]):
                older.append(result)
            else:
                found.setdefault((run["task"], run["case"], run["harness"], run["model"]), []).append(result)
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for task in config.tasks:
        for harness in config.harnesses:
            for model in models_of(config, harness):
                grouped[task, harness, model] = []
                for case in plugins.use_cases(task):
                    if not (made := found.get((task, case.id, harness, model))):
                        raise SystemExit(f"outputs/ has no current run of {task} case {case.id} on {harness} and {model}: run it with ./run.sh sweep first")
                    grouped[task, harness, model] += made
    return grouped, older


def right(result: dict) -> bool:
    return result["result"]["error"] is None and result["result"]["check"]["correct"]


def why(result: dict) -> str:
    return result["result"]["error"] if result["result"]["error"] is not None else result["result"]["check"]["reason"]


def stats(results: list[dict]) -> dict[str, float]:
    """Runs, runs right, runs that ended in an error, mean tokens (input, of it cached and not, output), seconds (in all and
    in tools), model calls and tool calls per run, and total cost."""
    tokens = [r["efficiency"]["tokens"] for r in results]
    return {
        "runs": len(results),
        "right": sum(map(right, results)),
        "errors": sum(r["result"]["error"] is not None for r in results),
        "cached": mean(t["cached_input"] for t in tokens),
        "uncached": mean(t["input"] - t["cached_input"] for t in tokens),
        "input": mean(t["input"] for t in tokens),
        "output": mean(t["output"] for t in tokens),
        "seconds": mean(r["efficiency"]["seconds"]["total"] for r in results),
        "tool_seconds": mean(r["efficiency"]["seconds"]["tools"] for r in results),
        "model_calls": mean(r["efficiency"]["model_calls"] for r in results),
        "calls": mean(r["efficiency"]["tool_calls"] for r in results),
        "cost": sum(r["efficiency"]["cost_usd"] for r in results),
    }


def change(before: float, after: float) -> str:
    """The change from before to after, in whole percent with its sign (0 without one)."""
    if not before:
        return "--"
    value = round(100 * (after - before) / before)
    return f"{value:+d}" if value else "0"


def values_of(s: dict[str, float]) -> dict[str, str]:
    """A stats dict's macros' values, as the report prints them."""
    return {
        "Runs": str(s["runs"]),
        "Right": str(s["right"]),
        "Errors": str(s["errors"]),
        "Wrong": str(s["runs"] - s["right"] - s["errors"]),
        "Accuracy": f"{100 * s['right'] / s['runs']:.0f}",
        "Input": f"{s['input']:,.0f}",
        "Cached": f"{s['cached']:,.0f}",
        "Uncached": f"{s['uncached']:,.0f}",
        "CachedShare": f"{100 * s['cached'] / s['input']:.0f}" if s["input"] else "--",
        "Output": f"{s['output']:,.0f}",
        "Seconds": f"{s['seconds']:.1f}",
        "Cost": f"{s['cost']:.2f}",
        "CostPerRun": f"{s['cost'] / s['runs']:.4f}",
        "Calls": f"{s['calls']:.1f}",
        "ModelCalls": f"{s['model_calls']:.1f}",
        "InputPerCall": f"{s['input'] / s['model_calls']:,.0f}" if s["model_calls"] else "--",
        "ToolShare": f"{100 * s['tool_seconds'] / s['seconds']:.0f}" if s["seconds"] else "--",
    }


def compared(name: str, before: dict[str, float], after: dict[str, float]) -> list[str]:
    """\\Compare<name><Key>Change: the variant's change from the base, in percent, for each measure the report compares."""
    keys = {"Input": "input", "Cached": "cached", "Uncached": "uncached", "Output": "output", "Seconds": "seconds", "Calls": "calls", "ModelCalls": "model_calls"}
    found = {key: change(before[field], after[field]) for key, field in keys.items()}
    found["InputPerCall"] = change(before["input"] / before["model_calls"], after["input"] / after["model_calls"]) if before["model_calls"] and after["model_calls"] else "--"
    found["CostPerRun"] = change(before["cost"] / before["runs"], after["cost"] / after["runs"])
    return [f"\\newcommand{{\\{macro('Compare', name)}{key}Change}}{{{value}}}" for key, value in found.items()]


def listed(names: list[str]) -> str:
    """A sweep's list argument, for \\texttt, breakable after each comma."""
    return ",\\allowbreak ".join(tex(name) for name in names)


def numbers(config: ReportConfig, grouped: dict[tuple[str, str, str], list[dict]]) -> str:
    """For each harness and model over all the tasks, e.g. \\CodexDeepseekVFourOneFlashOneZeroOneSevenAccuracy, its
    stats (values_of), and per task its mean tool calls per run (e.g. ...OneSevenMeetingSlotFinderCalls, the course's
    difficulty measure on codex), and for the base and every variant on each model of a comparison all its stats per task
    (e.g. ...OneSevenMeetingSlotFinderInput); each variant's change from the base on each of its models, over all tasks
    and per task (\\ComparePiToolcacheBatchGeminiThreeOneFlashLiteInputChange, ...LiteMeetingSlotFinderInputChange:
    compared), and the same for the variant on the first model under shorter names (\\CompareInputChange,
    \\CompareMeetingSlotFinderInputChange); per model, over the reference harnesses, the runs, the failed runs, those
    that ended in an error and those whose final reply had no answer block (e.g. \\GeminiThreeOneFlashLiteFailures,
    ...Errors, ...NoAnswer); then \\TotalRuns and \\TotalCost of every run counted, and the sweeps that made the runs:
    \\SweepTaskZero (the reference harnesses on every model), \\SweepCompare (the base and the variant on the first model,
    with \\CompareRepeats, the fewest runs any case has on either) and, per variant, \\SweepComparePiToolcacheBatch (the
    base and that variant on its models, with \\CompareRepeatsPiToolcacheBatch); the spread across repeats (spread); and
    \\ModelNames, the models listed."""
    lines = []
    first = config.models[0]
    variants = variants_of(config)
    compared_models = {model for _, model in comparisons(config)}
    for harness in config.harnesses:
        for model in models_of(config, harness):
            s = stats([r for task in config.tasks for r in grouped[task, harness, model]])
            lines += [f"\\newcommand{{\\{macro(harness, short(model))}{key}}}{{{value}}}" for key, value in values_of(s).items()]
            full = harness in variants or (harness == config.base and model in compared_models)
            for task in config.tasks:
                t = stats(grouped[task, harness, model])
                chosen = values_of(t) if full else {"Calls": values_of(t)["Calls"]}
                lines += [f"\\newcommand{{\\{macro(harness, short(model), task)}{key}}}{{{value}}}" for key, value in chosen.items()]

    def over(harness: str, model: str, tasks: list[str]) -> dict[str, float]:
        return stats([r for task in tasks for r in grouped[task, harness, model]])

    if (config.variant, first) in comparisons(config):
        lines += compared("", over(config.base, first, config.tasks), over(config.variant, first, config.tasks))
        for task in config.tasks:
            lines += compared(task, over(config.base, first, [task]), over(config.variant, first, [task]))
    for variant, model in comparisons(config):
        name = f"{variant} {short(model)}"
        lines += compared(name, over(config.base, model, config.tasks), over(variant, model, config.tasks))
        for task in config.tasks:
            lines += compared(f"{name} {task}", over(config.base, model, [task]), over(variant, model, [task]))
        lines.append(compare_table(config, grouped, variant, model))
    references = [harness for harness in config.harnesses if harness not in variants]
    for model in config.models:
        made = [r for task in config.tasks for harness in references for r in grouped[task, harness, model]]
        failed = [r for r in made if not right(r)]
        lines += [
            f"\\newcommand{{\\{macro(short(model))}Runs}}{{{len(made)}}}",
            f"\\newcommand{{\\{macro(short(model))}Failures}}{{{len(failed)}}}",
            f"\\newcommand{{\\{macro(short(model))}Errors}}{{{sum(r['result']['error'] is not None for r in made)}}}",
            f"\\newcommand{{\\{macro(short(model))}NoAnswer}}{{{sum(NO_ANSWER.search(why(r)) is not None for r in failed)}}}",
        ]
    every = [r for made in grouped.values() for r in made]
    lines += [f"\\newcommand{{\\TotalRuns}}{{{len(every)}}}", f"\\newcommand{{\\TotalCost}}{{{sum(r['efficiency']['cost_usd'] for r in every):.2f}}}"]

    def fewest(variant: str, models: list[str]) -> int:
        """The fewest runs any case has on the base or the variant, on any of the models."""
        per_case: dict[tuple[str, str, str, str], int] = {}
        for model in models:
            for task in config.tasks:
                for harness in (config.base, variant):
                    for r in grouped[task, harness, model]:
                        per_case[task, r["run"]["case"], harness, model] = per_case.get((task, r["run"]["case"], harness, model), 0) + 1
        return min(per_case.values())

    tasks = f"'tasks=[{listed(config.tasks)}]'"
    names = ["\\texttt{" + tex(model).replace("/", "/\\allowbreak ") + "}" for model in config.models]
    lines += [
        f"\\newcommand{{\\SweepTaskZero}}{{./run.sh sweep {tasks} 'harnesses=[{listed(references)}]' 'models=[{listed(config.models)}]'}}",
        f"\\newcommand{{\\ModelNames}}{{{' and '.join([', '.join(names[:-1]), names[-1]] if len(names) > 1 else names)}}}",
    ]
    if (config.variant, first) in comparisons(config):
        repeats_made = fewest(config.variant, [first])
        lines += [
            f"\\newcommand{{\\SweepCompare}}{{./run.sh sweep {tasks} 'harnesses=[{listed([config.base, config.variant])}]' 'models=[{listed([first])}]' repeats={repeats_made}}}",
            f"\\newcommand{{\\CompareRepeats}}{{{repeats_made}}}",
        ]
        lines += spread(config, grouped, config.variant, first, repeats_made, ("Base", "Cache"), "SpreadTable")
    for variant, models in variants.items():
        made = fewest(variant, models)
        lines += [
            f"\\newcommand{{\\{macro('SweepCompare', variant)}}}{{./run.sh sweep {tasks} 'harnesses=[{listed([config.base, variant])}]' 'models=[{listed(models)}]' repeats={made}}}",
            f"\\newcommand{{\\{macro('CompareRepeats', variant)}}}{{{made}}}",
        ]
        for model in models:
            name = macro(variant, short(model))
            lines += spread(config, grouped, variant, model, fewest(variant, [model]), (f"{name}Base", f"{name}Variant"), f"SpreadTable{name}")
    return "\n".join(lines) + "\n"


def compare_table(config: ReportConfig, grouped: dict[tuple[str, str, str], list[dict]], variant: str, model: str) -> str:
    """\\CompareTable<Variant><Model>: per task and over all the tasks, the base's and the variant's runs right, mean input
    tokens and model calls per run, and the variant's change in each and in cost per run."""
    rows = []
    for label, tasks in [*((tex(task), [task]) for task in config.tasks), ("All tasks", config.tasks)]:
        b = stats([r for task in tasks for r in grouped[task, config.base, model]])
        v = stats([r for task in tasks for r in grouped[task, variant, model]])
        rows.append(
            ("\\midrule " if label == "All tasks" else "")
            + f"{label} & {b['right']}/{b['runs']} & {v['right']}/{v['runs']} & {b['input']:,.0f} & {v['input']:,.0f} & {change(b['input'], v['input'])} & "
            f"{b['model_calls']:.1f} & {v['model_calls']:.1f} & {change(b['model_calls'], v['model_calls'])} & {change(b['cost'] / b['runs'], v['cost'] / v['runs'])} \\\\"
        )
    table = [
        "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrrrr}\\toprule",
        " & \\multicolumn{2}{c}{Runs right} & \\multicolumn{3}{c}{Input tokens per run} & \\multicolumn{3}{c}{Model calls per run} & Cost per run \\\\",
        f"Task & \\texttt{{{tex(config.base)}}} & variant & \\texttt{{{tex(config.base)}}} & variant & change (\\%) & \\texttt{{{tex(config.base)}}} & variant & change (\\%) & change (\\%) \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{center}",
    ]
    return f"\\newcommand{{\\{macro('CompareTable', variant, short(model))}}}{{" + "\n".join(table) + "}"


def spread(config: ReportConfig, grouped: dict[tuple[str, str, str], list[dict]], variant: str, model: str, repeats_made: int, names: tuple[str, str], table_name: str) -> list[str]:
    """How stable a comparison is across its repeats: each case's runs on the base and the variant on the model taken in
    the order they started, the k-th run of every case making repeat k. Per task and harness, the runs right and the mean
    input tokens of each repeat (\\<table_name>); over all tasks, the lowest and highest of each across the repeats (e.g.
    \\SpreadBaseRightLow, \\SpreadCacheInputHigh, with names ("Base", "Cache"))."""

    def by_repeat(made: list[dict]) -> list[list[dict]]:
        cases: dict[tuple[str, str], list[dict]] = {}
        for r in made:
            cases.setdefault((r["run"]["task"], r["run"]["case"]), []).append(r)
        ordered = [sorted(runs, key=lambda r: r["run"]["started_at"]) for runs in cases.values()]
        return [[runs[k] for runs in ordered] for k in range(repeats_made)]

    rows, lines = [], []
    for harness, name in zip((config.base, variant), names, strict=True):
        overall = by_repeat([r for task in config.tasks for r in grouped[task, harness, model]])
        rights = [sum(map(right, made)) for made in overall]
        inputs = [mean(r["efficiency"]["tokens"]["input"] for r in made) for made in overall]
        lines += [
            f"\\newcommand{{\\Spread{name}RightLow}}{{{min(rights)}}}",
            f"\\newcommand{{\\Spread{name}RightHigh}}{{{max(rights)}}}",
            f"\\newcommand{{\\Spread{name}Cases}}{{{len(overall[0])}}}",
            f"\\newcommand{{\\Spread{name}InputLow}}{{{min(inputs):,.0f}}}",
            f"\\newcommand{{\\Spread{name}InputHigh}}{{{max(inputs):,.0f}}}",
        ]
    for task in config.tasks:
        for harness in (config.base, variant):
            repeats = by_repeat(grouped[task, harness, model])
            right_by = " / ".join(f"{sum(map(right, made))}" for made in repeats)
            input_by = " / ".join(f"{mean(r['efficiency']['tokens']['input'] for r in made):,.0f}" for made in repeats)
            rows.append(f"{tex(task) if harness == config.base else ''} & \\texttt{{{tex(harness)}}} & {right_by} & {input_by} \\\\")
    table = [
        "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llcc}\\toprule",
        f"Task & Harness & Runs right, repeat 1 / \\ldots / {repeats_made} & Input tokens per run, repeat 1 / \\ldots / {repeats_made} \\\\\\midrule",
        *rows,
        "\\bottomrule\\end{tabular}\\end{center}",
    ]
    return lines + [f"\\newcommand{{\\{table_name}}}{{" + "\n".join(table) + "}"]


def task0(config: ReportConfig, grouped: dict[tuple[str, str, str], list[dict]]) -> str:
    """One table per task: a row per model and harness with the mean of each measurement over its runs (and of its tool
    calls) and the runs right, then every failed run with the verifier's reason or the harness's error."""
    parts = []
    for task in config.tasks:
        rows, failures = [], []
        for model in config.models:
            for harness in config.harnesses:
                if (task, harness, model) not in grouped:
                    continue
                made = grouped[task, harness, model]
                s = stats(made)
                rows.append(
                    f"{tex(short(model))} & {tex(harness)} & {s['cached']:,.0f} & {s['input']:,.0f} & {s['output']:,.0f} & {s['calls']:.1f} & {s['right']}/{s['runs']} & {s['seconds']:.1f} \\\\"
                )
                failures += [f"{tex(short(model))}, {tex(harness)}, case {r['run']['case']}: {tex(why(r))}" for r in made if not right(r)]
        parts += [
            f"\\paragraph{{{tex(task)}.}}",
            "\\begin{center}\\footnotesize\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular}{llrrrrcr}\\toprule",
            "Model & Harness & Cached & Input (incl.\\ cached) & Output & Tool calls & Right & Latency (s) \\\\\\midrule",
            *rows,
            "\\bottomrule\\end{tabular}\\end{center}",
            "\\noindent Failures: " + ("; ".join(failures) if failures else "none") + ".\n",
        ]
    return "\n".join(parts)


def figure(config: ReportConfig, grouped: dict[tuple[str, str, str], list[dict]]) -> None:
    """The share of runs right and the mean input tokens per run, by task, a bar per harness, on the first model."""
    model = config.models[0]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    width = 0.8 / len(config.harnesses)
    for i, harness in enumerate(config.harnesses):
        xs = [t + (i - (len(config.harnesses) - 1) / 2) * width for t in range(len(config.tasks))]
        s = [stats(grouped[task, harness, model]) for task in config.tasks]
        color = PALETTE[i % len(PALETTE)]
        top.bar(xs, [100 * x["right"] / x["runs"] for x in s], width, label=harness, color=color, edgecolor="white", linewidth=0.8)
        bottom.bar(xs, [x["input"] for x in s], width, color=color, edgecolor="white", linewidth=0.8)
    for axis in (top, bottom):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        axis.set_axisbelow(True)
    top.set_ylim(0, 125)
    top.set_yticks(range(0, 101, 20))
    top.set_ylabel("Runs right (%)")
    bottom.set_ylabel("Input tokens per run")
    bottom.set_xticks(range(len(config.tasks)), config.tasks, rotation=20, ha="right", fontsize=8)
    top.legend(fontsize=8, ncol=len(config.harnesses), loc="upper center")
    top.set_title(model, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "main_plot.pdf")


def main(config: ReportConfig) -> None:
    grouped, older = runs(config)
    (HERE / "numbers.tex").write_text(numbers(config, grouped), encoding="utf-8")
    (HERE / "task0.tex").write_text(task0(config, grouped), encoding="utf-8")
    figure(config, grouped)
    repeats.write(config.tasks, config.models[0], config.base, config.variant, grouped, older)
    references = [harness for harness in config.harnesses if harness not in variants_of(config)]
    repeats.census(config.tasks, [(harness, model) for harness in references for model in config.models], grouped)
    if config.batch:
        batch.write(config.tasks, config.base, config.batch, models_of(config, config.batch), grouped)
    print(f"wrote numbers.tex, task0.tex, main_plot.pdf, repeats.tex, repeats_plot.pdf, census.tex{' and batch.tex' if config.batch else ''} in {HERE}")


if __name__ == "__main__":
    main(load_config(ReportConfig, [str(HERE / "report.yaml"), *sys.argv[1:]]))
