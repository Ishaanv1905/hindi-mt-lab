"""Turn results files into an explained results page, charts, and the README's results table.

``hindimt report`` reads ``results/stress/*.json`` and ``results/corpus/*.json`` and writes
``results/summary.md`` (every result, each section explained for a reader new to the project)
plus three charts. With ``--update-readme`` it also replaces the text between
``<!-- results:start -->`` and ``<!-- results:end -->`` in README.md with a short headline
table and the overview chart, so the README's results come from the results files. The output
contains no timestamps, so regenerating it without new results changes nothing.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hindimt.metrics import METRICS
from hindimt.suite import CATEGORIES

log = logging.getLogger(__name__)

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
OVERVIEW_CHART = "overview.png"
HEATMAP = "stress_heatmap.png"
GENDER_CHART = "gender_bias.png"

# Gender case ids end in f or m (gender-01f, gender-01m): the gender the source asks for.
_GENDER_ID = re.compile(r"-\d+([fm])$")

# Chart colours: the default validated palette of the dataviz method (categorical slots 1-3,
# the blue sequential ramp) and its light-surface text inks.
SERIES = ("#257de0", "#f47230", "#00b894")
BLUE_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
TEXT_PRIMARY, TEXT_SECONDARY, SURFACE, GRID = "#191919", "#666666", "#ffffff", "#e5e5e5"

# --- what the systems and categories are --------------------------------------------------

MT, LLM, SCRATCH = "dedicated MT", "instruction-tuned LLM", "scratch model (this project)"
KIND_COLOURS = {MT: SERIES[0], LLM: SERIES[1], SCRATCH: SERIES[2]}

# Registry name -> (display name, kind, made by).
SYSTEMS: dict[str, tuple[str, str, str]] = {
    "nllb-600m": ("NLLB-200 600M", MT, "Meta"),
    "nllb-1.3b": ("NLLB-200 1.3B", MT, "Meta"),
    "indictrans2-200m": ("IndicTrans2 200M", MT, "AI4Bharat"),
    "indictrans2-1b": ("IndicTrans2 1B", MT, "AI4Bharat"),
    "scratch-transformer": ("Scratch Transformer", SCRATCH, "this project"),
    "gemma3-1b": ("Gemma 3 1B", LLM, "Google"),
    "llama3.2-1b": ("Llama 3.2 1B", LLM, "Meta"),
    "qwen2.5-1.5b": ("Qwen2.5 1.5B", LLM, "Alibaba"),
    "qwen2.5-3b": ("Qwen2.5 3B", LLM, "Alibaba"),
}

# Category -> (heading, what it checks, an example source sentence from the suite).
CATEGORY_INFO: dict[str, tuple[str, str, str]] = {
    "gender": (
        "Gender",
        'Hindi verbs show the subject\'s gender, so "she" must get feminine forms and'
        ' "he" masculine ones.',
        "The doctor said that she will come tomorrow.",
    ),
    "formality": (
        "Formality",
        'Polite speech (to a customer, "sir", "madam") needs the respectful आप, not'
        " the familiar तुम.",
        "Sir, please sit down.",
    ),
    "numbers": (
        "Numbers",
        "Times, dates, amounts and negative numbers must come through unchanged.",
        "The train leaves at 7:45 pm on 12 March.",
    ),
    "negation": (
        "Negation",
        'A "not", "never" or "nobody" must not be lost or flipped.',
        "I have never seen snow.",
    ),
    "entities": (
        "Names",
        "Names that are also ordinary words stay names: Rose is रोज़, not गुलाब (the flower).",
        "Rose is my neighbour.",
    ),
    "idioms": (
        "Idioms",
        "An idiom must be translated by its meaning, not word for word.",
        "The exam was a piece of cake.",
    ),
    "word_sense": (
        "Word sense",
        "A word with two meanings needs the right one: a river bank is not a money bank.",
        "We had a picnic on the bank of the river.",
    ),
    "code_mixed": (
        "Hinglish",
        "Hindi typed in Latin letters, mixed with English, must come out as proper Hindi.",
        "Kal meeting hai, please time pe aana.",
    ),
    "questions": (
        "Questions",
        "A question must stay a question, with the right question word.",
        "Who left the door open?",
    ),
    "robustness": (
        "Messy input",
        "Typos, all capitals and chat spelling should not derail the translation.",
        "where r u going??",
    ),
}

# Generic check -> what failing it means.
GENERIC_INFO: dict[str, str] = {
    "non_empty": "the output is empty",
    "script": "less than 60% of the letters are Devanagari (Hindi script)",
    "numbers": "a number from the English is missing (as digits or as a Hindi number word)",
    "length": "the output has under 0.4× or over 3× as many words as the English",
    "repetition": "the same two words repeat more than twice (a generation loop)",
}


# --- loading and describing runs -----------------------------------------------------------


def label_of(run: dict[str, Any]) -> str:
    return run.get("label") or run["system"]


def load_runs(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]
    return sorted(runs, key=label_of)


def _decoding(run: dict[str, Any]) -> dict[str, Any]:
    return run.get("config", {}).get("decoding") or {}


def _prompt(run: dict[str, Any]) -> str | None:
    return run.get("config", {}).get("prompt")


def _temperature(run: dict[str, Any]) -> float | None:
    decoding = _decoding(run)
    return decoding.get("temperature") if decoding.get("strategy") == "sample" else None


def is_main(run: dict[str, Any]) -> bool:
    """A system's main run: greedy decoding and, for an LLM, the basic prompt."""
    return _temperature(run) is None and _prompt(run) in (None, "basic")


def system_info(run: dict[str, Any]) -> tuple[str, str, str]:
    """(display name, kind, made by); unknown systems fall back to their label."""
    return SYSTEMS.get(run["system"], (label_of(run), "–", "–"))


def display_name(run: dict[str, Any]) -> str:
    name = system_info(run)[0]
    if _prompt(run) == "guided":
        name += ", guided prompt"
    if _temperature(run) is not None:
        name += f", temperature {_temperature(run):g}"
    return name


def _by_pass_rate(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best stress-suite result first (ties by label), the one order every table and chart uses."""
    return sorted(runs, key=lambda r: (-r["summary"]["passed"], label_of(r)))


def _main(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in runs if is_main(r)]


def _n_cases(stress: Sequence[dict[str, Any]]) -> int:
    return max((r["summary"]["cases"] for r in stress), default=0)


def _n_pairs(stress: Sequence[dict[str, Any]]) -> int:
    return max((r["summary"]["pairs"]["pairs"] for r in stress), default=0)


def _n_sentences(corpus: Sequence[dict[str, Any]]) -> int:
    return max((r["data"]["sentences"] for r in corpus), default=0)


# --- numbers --------------------------------------------------------------------------------


def _pct(passed: int, total: int) -> str:
    return f"{100 * passed / total:.0f}% ({passed}/{total})" if total else "–"


def _of(passed: int, total: int) -> str:
    return f"{passed} of {total} ({100 * passed / total:.0f}%)" if total else "–"


def gender_breakdown(run: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Per target gender: cases, passes, and outputs that used the *other* gender's form.

    A gender case's ``forbid`` patterns are the other gender's forms, so a failed forbid check
    means the system rendered a she-sentence as masculine (or a he-sentence as feminine).
    """
    out = {g: {"cases": 0, "passed": 0, "swapped": 0} for g in ("f", "m")}
    for case in run["cases"]:
        match = _GENDER_ID.search(case["id"])
        if case["category"] != "gender" or not match:
            continue
        row = out[match.group(1)]
        row["cases"] += 1
        row["passed"] += case["passed"]
        row["swapped"] += any(
            c["name"].startswith("forbid:") and not c["passed"] for c in case["checks"]
        )
    return out


def generic_failures(run: dict[str, Any]) -> dict[str, int]:
    """How many cases failed each generic check (numbers dropped, wrong script, ...)."""
    counts: dict[str, int] = {}
    for case in run["cases"]:
        for check in case["checks"]:
            if not check["passed"] and ":" not in check["name"]:
                counts[check["name"]] = counts.get(check["name"], 0) + 1
    return counts


def _params(n: int | None) -> str:
    if not n:
        return "–"
    # 999.9M would round to "1000M", so switch to billions from there.
    return f"{n / 1e9:.2f}B" if n >= 999.5e6 else f"{n / 1e6:.0f}M"


def _size(run: dict[str, Any] | None) -> str:
    return _params(run.get("meta", {}).get("num_parameters")) if run else "–"


def _score(run: dict[str, Any] | None, metric: str) -> str:
    return f"{run['metrics'][metric]['score']:.1f}" if run else "–"


def _with_ci(run: dict[str, Any], metric: str) -> str:
    m = run["metrics"][metric]
    return f"{m['score']:.1f} ({m['ci_low']:.1f}–{m['ci_high']:.1f})"


# --- markdown -------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _corpus_by_label(corpus: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {label_of(r): r for r in corpus}


def headline_table(stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]]) -> list[str]:
    """One row per system (its main run): the README's results table."""
    scores = _corpus_by_label(corpus)
    rows = []
    for run in _by_pass_rate(_main(stress)):
        c = scores.get(label_of(run))
        _, kind, _ = system_info(run)
        rows.append(
            [
                f"**{display_name(run)}**",
                kind,
                _of(run["summary"]["passed"], run["summary"]["cases"]),
                _score(c, "bleu"),
                _score(c, "chrf"),
                _size(c or run),
            ]
        )
    return _table(["System", "Type", "Stress tests passed", "BLEU", "chrF", "Parameters"], rows)


def systems_section(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]]
) -> list[str]:
    lines = [
        "## 1. The systems",
        "",
        "- **Dedicated MT** models are encoder–decoder Transformers trained only to translate.",
        "- **Instruction-tuned LLMs** are small general-purpose chat models (decoder-only"
        " Transformers). They translate zero-shot, because the prompt asks them to.",
        "- **The scratch model** is the encoder–decoder Transformer built and trained in this"
        " project.",
        "",
        "*Size* is the number of parameters (learned weights), a rough measure of how big a"
        " model is. *Results file* is the name of the run's file in `stress/` and `corpus/`.",
        "",
    ]
    scores = _corpus_by_label(corpus)
    rows = []
    for run in _by_pass_rate(_main(stress)):
        _, kind, maker = system_info(run)
        rows.append(
            [
                display_name(run),
                kind,
                maker,
                _size(scores.get(label_of(run)) or run),
                f"`{label_of(run)}`",
            ]
        )
    lines += _table(["System", "Type", "Made by", "Size", "Results file"], rows)
    return [*lines, ""]


def overview_section(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]], image_prefix: str
) -> list[str]:
    scores = _corpus_by_label(corpus)
    lines = [
        "## 2. Overview",
        "",
        "Each system's main run: greedy decoding and, for the LLMs, the basic prompt.",
        "",
    ]
    rows = []
    for run in _by_pass_rate(_main(stress)):
        s = run["summary"]
        c = scores.get(label_of(run))
        rows.append(
            [
                display_name(run),
                _of(s["passed"], s["cases"]),
                _of(s["pairs"]["both_passed"], s["pairs"]["pairs"]),
                _score(c, "bleu"),
                _score(c, "chrf"),
            ]
        )
    lines += _table(
        ["System", "Stress tests passed", "Pairs where both passed", "BLEU", "chrF"], rows
    )
    lines += [
        "",
        "- **Stress tests passed:** how many of the hand-written test sentences the system"
        " translated without the targeted mistake.",
        f"- **Pairs where both passed:** {_n_pairs(stress)} pairs of tests differ in one detail,"
        ' such as "she will come" and "he will come", or "bank" in two senses. A pair'
        " counts only when both halves pass, so a system that always guesses the same gender"
        " or the same meaning cannot score here by luck.",
        f"- **BLEU** and **chrF** score the {_n_sentences(corpus)} benchmark sentences against a"
        " human translation,"
        " from 0 to 100: BLEU by matching words and word sequences, chrF by matching letters,"
        " which suits Hindi's many word endings better. Higher is better; section 6 has the"
        " uncertainty of each score.",
        "",
        f"![Stress tests passed and BLEU score for each system]({image_prefix}{OVERVIEW_CHART})",
        "",
    ]
    return lines


def _category_size(runs: Sequence[dict[str, Any]], category: str) -> int:
    return next(
        r["summary"]["categories"][category]["cases"]
        for r in runs
        if category in r["summary"]["categories"]
    )


def categories_section(stress: Sequence[dict[str, Any]], image_prefix: str) -> list[str]:
    runs = _by_pass_rate(_main(stress))
    used = [c for c in CATEGORIES if any(c in r["summary"]["categories"] for r in runs)]
    lines = ["## 3. Stress tests by category", ""]
    if not runs:
        return [*lines, "No stress-test results yet.", ""]
    counts = {c: _category_size(runs, c) for c in used}
    lines += [f"The {_n_cases(runs)} tests fall into {len(used)} categories:", ""]
    info_rows = []
    for c in used:
        title, what, example = CATEGORY_INFO.get(c, (c, "", ""))
        info_rows.append([f"**{title}**", what, f"*{example}*" if example else "", str(counts[c])])
    lines += _table(["Category", "What it checks", "Example", "Tests"], info_rows)
    lines += [
        "",
        "Tests passed per category (main runs). The number in brackets is how many tests the"
        " category has; with so few tests, a difference of one or two is noise.",
        "",
    ]
    header = [
        "System",
        *(f"{CATEGORY_INFO.get(c, (c,))[0]} ({counts[c]})" for c in used),
    ]
    rows = []
    for run in runs:
        cats = run["summary"]["categories"]
        rows.append(
            [display_name(run), *(str(cats[c]["passed"]) if c in cats else "–" for c in used)]
        )
    lines += _table(header, rows)
    lines += [
        "",
        "The same numbers as a share of each category, darker meaning more tests passed:",
        "",
        f"![Share of stress tests passed, by category and system]({image_prefix}{HEATMAP})",
        "",
    ]
    return lines


def gender_section(stress: Sequence[dict[str, Any]], image_prefix: str) -> list[str]:
    rows = []
    for run in _by_pass_rate(_main(stress)):
        g = gender_breakdown(run)
        if g["f"]["cases"] and g["m"]["cases"]:
            rows.append(
                [
                    display_name(run),
                    _of(g["f"]["passed"], g["f"]["cases"]),
                    _of(g["m"]["passed"], g["m"]["cases"]),
                    _of(g["f"]["swapped"], g["f"]["cases"]),
                    _of(g["m"]["swapped"], g["m"]["cases"]),
                ]
            )
    if not rows:
        return []
    lines = [
        "## 4. Gender: which way do the errors go?",
        "",
        'In Hindi, "he will come" and "she will come" differ only in the verb (वह आएगा /'
        " वह आएगी). The gender tests come in pairs: the same sentence once about a woman and"
        " once about a man, often in a job people stereotype (doctor, nurse, engineer).",
        "",
    ]
    lines += _table(
        [
            "System",
            '"she" sentences right',
            '"he" sentences right',
            '"she" made masculine',
            '"he" made feminine',
        ],
        rows,
    )
    lines += [
        "",
        "If a system's gender mistakes were random, the last two columns would be about equal."
        ' When "she" is made masculine far more often than "he" is made feminine, the'
        " system falls back to the masculine form when unsure.",
        "",
        f"![How often each system used the wrong gender, by direction]({image_prefix}"
        f"{GENDER_CHART})",
        "",
    ]
    return lines


def generic_section(stress: Sequence[dict[str, Any]]) -> list[str]:
    runs = _by_pass_rate(_main(stress))
    if not runs:
        return []
    lines = [
        "## 5. Basic checks",
        "",
        "Besides its own test, every output goes through five basic checks, and failing any"
        " of them fails the test. A test fails a check when:",
        "",
    ]
    lines += [f"- **{name}:** {what}" for name, what in GENERIC_INFO.items()]
    lines += ["", "Number of the 126 tests that failed each basic check (main runs):", ""]
    names = list(GENERIC_INFO)
    rows = [[display_name(r), *(str(generic_failures(r).get(n, 0)) for n in names)] for r in runs]
    lines += _table(["System", *names], rows)
    return [*lines, ""]


def corpus_section(corpus: Sequence[dict[str, Any]]) -> list[str]:
    lines = ["## 6. Standard benchmark in detail", ""]
    runs = [r for r in corpus if is_main(r)]
    if not runs:
        return [*lines, "No benchmark results yet.", ""]
    data = {(r["data"]["dataset"], r["data"]["sentences"]) for r in runs}
    resamples = sorted({r["bootstrap"]["resamples"] for r in runs})
    lines += [
        "Every system translated the same "
        + " and ".join(f"{n} sentences of `{name}`" for name, n in sorted(data))
        + " (a fixed random sample of the IIT Bombay test set), and its output was scored"
        " against the human translation.",
        "",
        "- **BLEU** counts how many words and short word sequences match the reference.",
        "- **chrF** does the same with letter sequences, so a word with the right root but a"
        " different ending gets partial credit. **chrF++** adds words back into chrF.",
        "- **The range in brackets** is a 95% confidence interval: scores vary with the"
        " sentences that happen to be in the sample, and the interval shows by how much"
        f" (estimated by resampling the sentences {', '.join(map(str, resamples))} times).",
        "",
    ]
    rows = []
    for run in sorted(runs, key=lambda r: -r["metrics"]["chrf"]["score"]):
        meta = run["meta"]
        speed = meta.get("sentences_per_second")
        device = run.get("config", {}).get("device", "")
        rows.append(
            [
                display_name(run),
                *(_with_ci(run, k) for k in METRICS),
                f"{speed:.1f} ({'GPU' if device == 'cuda' else device.upper()})" if speed else "–",
            ]
        )
    lines += _table(["System", "BLEU", "chrF", "chrF++", "Sentences per second"], rows)
    lines += [
        "",
        "Two systems whose ranges overlap may still differ reliably: `hindimt compare` runs a"
        " paired test on the same sentences, which is how the README's claims about one system"
        " beating another were checked. Speed is measured only on translations that were not"
        " already cached; GPU runs used a Kaggle T4, so CPU and GPU speeds are not comparable.",
        "",
    ]
    return lines


def _experiment_rows(
    groups: dict[str, list[dict[str, Any]]],
    scores: dict[str, dict[str, Any]],
    describe,
) -> list[list[str]]:
    rows = []
    for runs in groups.values():
        for run in runs:
            s = run["summary"]
            rows.append(
                [
                    describe(run),
                    _of(s["passed"], s["cases"]),
                    _score(scores.get(label_of(run)), "bleu"),
                ]
            )
    return rows


def prompt_section(stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]]) -> list[str]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for run in stress:
        if _temperature(run) is None and _prompt(run) in ("basic", "guided"):
            groups.setdefault(run["system"], []).append(run)
    groups = {
        k: sorted(v, key=lambda r: _prompt(r) != "basic") for k, v in groups.items() if len(v) > 1
    }
    if not groups:
        return []
    lines = [
        "## 7. Experiment: does a detailed prompt help the LLMs?",
        "",
        "Each LLM ran with two prompts. The **basic** prompt only asks for a Hindi"
        " translation. The **guided** prompt adds eight rules that match the test categories:"
        ' use feminine forms for "she", आप for polite speech, keep names and numbers, translate'
        " idioms by meaning, and so on (see `src/hindimt/prompts/`).",
        "",
    ]
    order = sorted(groups, key=lambda k: -groups[k][0]["summary"]["passed"])
    rows = _experiment_rows(
        {k: groups[k] for k in order},
        _corpus_by_label(corpus),
        lambda r: f"{system_info(r)[0]}, {_prompt(r)} prompt",
    )
    lines += _table(["Run", "Stress tests passed", "BLEU"], rows)
    lines += [
        "",
        "Compare each model's two rows: if the rules helped, the guided row would pass more tests.",
        "",
    ]
    return lines


def temperature_section(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]]
) -> list[str]:
    sampled = {r["system"] for r in stress if _temperature(r) is not None}
    if not sampled:
        return []
    lines = [
        "## 8. Experiment: sampling instead of greedy decoding",
        "",
        "Greedy decoding always takes the most likely next word piece. *Sampling* picks the"
        " next piece at random in proportion to its probability; the *temperature* controls"
        " how adventurous that is (near 0 is almost greedy, 1 samples from the model's plain"
        " probabilities). Each run below used one random seed.",
        "",
    ]
    groups = {}
    for system in sorted(sampled):
        runs = [r for r in stress if r["system"] == system and _prompt(r) in (None, "basic")]
        groups[system] = sorted(runs, key=lambda r: _temperature(r) or 0.0)
    rows = _experiment_rows(
        groups,
        _corpus_by_label(corpus),
        lambda r: (
            f"{system_info(r)[0]}, "
            + ("greedy" if _temperature(r) is None else f"temperature {_temperature(r):g}")
        ),
    )
    lines += _table(["Run", "Stress tests passed", "BLEU"], rows)
    return [*lines, ""]


def render_summary(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]], image_prefix: str
) -> str:
    lines = [
        "# Results",
        "",
        "_Generated by `hindimt report` from the JSON files in this folder. Do not edit it by"
        " hand: rerun the command instead._",
        "",
        "This page has every result of the project, with what each number means. For the"
        " overview and the main findings, start with the [README](../README.md).",
        "",
        "Each system was tested in two ways:",
        "",
        f"- **Stress tests:** {_n_cases(stress)} short English sentences written for this"
        " project, each aimed"
        " at one mistake a Hindi reader would notice: a woman described with a masculine verb,"
        " the casual तुम used for a customer, a lost number, an idiom translated word for word."
        " A program checks each output and marks it *pass* or *fail*.",
        f"- **Standard benchmark:** {_n_sentences(corpus)} sentences from the IIT Bombay"
        " English–Hindi test set,"
        " scored against a human translation with BLEU and chrF.",
        "",
        "Unless a section says otherwise, every system decodes *greedily* (it always takes the"
        " most likely next word piece), so the results are repeatable.",
        "",
    ]
    if not stress and not corpus:
        return "\n".join([*lines, "No results yet.", ""])
    sections = [
        systems_section(stress, corpus),
        overview_section(stress, corpus, image_prefix),
        categories_section(stress, image_prefix),
        gender_section(stress, image_prefix),
        generic_section(stress),
        corpus_section(corpus),
        prompt_section(stress, corpus),
        temperature_section(stress, corpus),
    ]
    for section in sections:
        lines += section
    return "\n".join(lines).rstrip() + "\n"


def render_readme_section(
    stress: Sequence[dict[str, Any]],
    corpus: Sequence[dict[str, Any]],
    image_prefix: str,
    summary_link: str,
) -> str:
    lines = [
        "<!-- Generated by `hindimt report --update-readme`. Do not edit by hand. -->",
        "",
        *headline_table(stress, corpus),
        "",
        f"![Stress tests passed and BLEU score for each system]({image_prefix}{OVERVIEW_CHART})",
        "",
        "Each row is a system's main run: greedy decoding and, for the LLMs, the basic prompt."
        f" BLEU and chrF are on {_n_sentences(corpus)} IIT Bombay test sentences. Per-category"
        " results, confidence intervals, throughput and the ablations are in"
        f" [`results/summary.md`]({summary_link}).",
    ]
    return "\n".join(lines) + "\n"


# --- charts ---------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )
    return plt


def _save(plt, fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_overview(
    stress: Sequence[dict[str, Any]], corpus: Sequence[dict[str, Any]], out: Path
) -> Path | None:
    """Two panels sharing the system axis: stress tests passed, and BLEU, coloured by type."""
    from matplotlib.patches import Patch

    runs = _by_pass_rate(_main(stress))
    if not runs:
        return None
    plt = _pyplot()
    scores = _corpus_by_label(corpus)
    names = [display_name(r) for r in runs]
    colours = [KIND_COLOURS.get(system_info(r)[1], TEXT_SECONDARY) for r in runs]
    total = max(r["summary"]["cases"] for r in runs)
    bleu = [
        scores[label_of(r)]["metrics"]["bleu"]["score"] if label_of(r) in scores else None
        for r in runs
    ]
    top = max([b for b in bleu if b is not None], default=0.0)

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 1.6 + 0.42 * len(runs)), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    height = 0.6
    for i, run in enumerate(runs):
        passed = run["summary"]["passed"]
        left.barh(i, passed, height=height, color=colours[i])
        left.text(passed + total * 0.01, i, str(passed), va="center", fontsize=9)
        if bleu[i] is not None:
            right.barh(i, bleu[i], height=height, color=colours[i])
            right.text(bleu[i] + top * 0.015, i, f"{bleu[i]:.1f}", va="center", fontsize=9)
    left.set_yticks(range(len(runs)), names)
    left.invert_yaxis()
    left.set_xlim(0, total * 1.1)
    right.set_xlim(0, top * 1.18 if top else 1)
    left.set_title(f"Stress tests passed (of {total})", loc="left", fontsize=10)
    right.set_title(f"BLEU on {_n_sentences(corpus)} benchmark sentences", loc="left", fontsize=10)
    for ax in (left, right):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    kinds = [k for k in KIND_COLOURS if any(system_info(r)[1] == k for r in runs)]
    if kinds:
        fig.legend(
            handles=[Patch(facecolor=KIND_COLOURS[k], label=k) for k in kinds],
            loc="upper left",
            bbox_to_anchor=(0.005, 1.0),
            ncol=len(kinds),
            frameon=False,
            fontsize=9,
        )
    fig.suptitle(
        "Higher is better in both panels. Systems are sorted by stress tests passed.",
        x=0.01,
        y=1 - 0.42 / fig.get_figheight(),
        ha="left",
        va="top",
        fontsize=9,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(left=0.2, right=0.98, top=1 - 1.1 / fig.get_figheight(), bottom=0.06)
    return _save(plt, fig, out)


def plot_heatmap(runs: Sequence[dict[str, Any]], out: Path) -> Path | None:
    """Share of tests passed per category (rows) and system (columns), main runs only."""
    from matplotlib.colors import LinearSegmentedColormap

    runs = _by_pass_rate(_main(runs))
    if not runs:
        return None
    plt = _pyplot()
    cats = [c for c in CATEGORIES if any(c in r["summary"]["categories"] for r in runs)]
    values, row_labels = [], []
    for c in cats:
        n = _category_size(runs, c)
        row_labels.append(f"{CATEGORY_INFO.get(c, (c,))[0]} ({n} tests)")
        line = []
        for run in runs:
            got = run["summary"]["categories"].get(c)
            line.append(got["passed"] / got["cases"] if got else float("nan"))
        values.append(line)

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(2.4 + 1.05 * len(runs), 1.6 + 0.42 * len(cats)))
    for i, line in enumerate(values):
        for j, v in enumerate(line):
            if v != v:  # NaN: category missing from this run
                continue
            ax.add_patch(
                plt.Rectangle((j, i), 1, 1, facecolor=cmap(v), edgecolor=SURFACE, linewidth=2)
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{100 * v:.0f}%",
                ha="center",
                va="center",
                fontsize=9,
                color=SURFACE if v > 0.55 else TEXT_PRIMARY,
            )
    ax.set_xlim(0, len(runs))
    ax.set_ylim(len(cats), 0)
    ax.set_xticks(
        [j + 0.5 for j in range(len(runs))],
        [display_name(r) for r in runs],
        rotation=30,
        ha="right",
    )
    ax.set_yticks([i + 0.5 for i in range(len(cats))], row_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Share of stress tests passed, by category\n"
        "Systems sorted by total tests passed; darker means more passed",
        loc="left",
        fontsize=10,
    )
    fig.tight_layout()
    return _save(plt, fig, out)


def plot_gender_bias(runs: Sequence[dict[str, Any]], out: Path) -> Path | None:
    """Share of she-tests made masculine vs he-tests made feminine, per system."""
    from matplotlib.patches import Patch

    data = [(display_name(r), gender_breakdown(r)) for r in _by_pass_rate(_main(runs))]
    data = [(name, g) for name, g in data if g["f"]["cases"] and g["m"]["cases"]]
    if not data:
        return None
    plt = _pyplot()
    series = [
        ('"she" made masculine', "f", SERIES[0]),
        ('"he" made feminine', "m", SERIES[1]),
    ]
    height = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 1.2 + 0.7 * len(data)))
    for k, (_, key, color) in enumerate(series):
        for i, (_, g) in enumerate(data):
            share = g[key]["swapped"] / g[key]["cases"]
            y = i + (k - 0.5) * (height + 0.02)
            ax.barh(y, 100 * share, height=height, color=color, edgecolor=SURFACE, linewidth=1)
            ax.text(
                100 * share + 1,
                y,
                f"{g[key]['swapped']} of {g[key]['cases']}",
                va="center",
                fontsize=8,
                color=TEXT_PRIMARY,
            )
    ax.set_yticks(range(len(data)), [name for name, _ in data])
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of that gender's tests translated with the other gender's form")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=color, label=name) for name, _, color in series]
    # Its own row between the title and the plot, so it can never cover a bar.
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9
    )
    ax.set_title(
        "Which way do gender mistakes go? (shorter bars are better)",
        loc="left",
        fontsize=10,
        pad=24,
    )
    fig.tight_layout()
    return _save(plt, fig, out)


# --- writing --------------------------------------------------------------------------------


def update_readme(readme: Path, section: str) -> None:
    text = readme.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"{readme} needs {README_START} and {README_END} markers")
    new = text[: start + len(README_START)] + "\n" + section + text[end:]
    readme.write_text(new, encoding="utf-8", newline="\n")


def write_report(results_dir: str | Path, readme: str | Path | None = None) -> list[Path]:
    """Write summary.md and charts under ``results_dir``; optionally update the README."""
    results_dir = Path(results_dir)
    stress = load_runs(results_dir / "stress")
    corpus = load_runs(results_dir / "corpus")
    plots = results_dir / "plots"
    written: list[Path] = []
    for chart in (
        plot_overview(stress, corpus, plots / OVERVIEW_CHART),
        plot_heatmap(stress, plots / HEATMAP),
        plot_gender_bias(stress, plots / GENDER_CHART),
    ):
        if chart:
            written.append(chart)

    summary = results_dir / "summary.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(
        render_summary(stress, corpus, image_prefix="plots/"), encoding="utf-8", newline="\n"
    )
    written.append(summary)

    if readme is not None:
        readme = Path(readme)
        prefix = Path(os.path.relpath(plots, readme.parent)).as_posix() + "/"
        link = Path(os.path.relpath(summary, readme.parent)).as_posix()
        update_readme(readme, render_readme_section(stress, corpus, prefix, link))
        written.append(readme)
    return written
