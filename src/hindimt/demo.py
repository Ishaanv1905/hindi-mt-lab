"""The logic behind the Gradio demo (``app/app.py``), kept free of Gradio so it can be tested.

Two parts:

* :class:`ModelPool` translates new text with the systems that fit the hardware (see
  :func:`demo_systems`), loading each one the first time it is needed.
* :class:`StressExplorer` shows the saved stress-suite results of every system, including the
  GPU-only LLMs, case by case.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hindimt.report import label_of, load_runs
from hindimt.suite import Case, load_cases
from hindimt.systems import Translator, get_system

SCRATCH_REPO = "ish05/hindimt-scratch-transformer"
MAX_INPUT_CHARS = 500


@dataclass(frozen=True)
class DemoSystem:
    label: str
    system: str
    options: dict[str, Any]
    note: str


def demo_systems(device: str = "cpu") -> tuple[DemoSystem, ...]:
    """The systems the demo translates with on ``device``.

    On a CPU, only the scratch Transformer and NLLB-200 600M are quick enough. On a GPU (the
    ZeroGPU Space) the larger NLLB and the best chat LLM join them. IndicTrans2 is never live:
    it needs transformers 4.x, while Gradio 6 needs huggingface_hub 1.x, which transformers 4.x
    rejects. The demo shows every system's saved stress-test outputs instead (StressExplorer).
    """
    systems = [
        DemoSystem(
            "Scratch Transformer (61M, this project)",
            "scratch-transformer",
            {"source": SCRATCH_REPO, "device": device},
            "trained from scratch on the IITB corpus",
        ),
        DemoSystem("NLLB-200 600M (Meta)", "nllb-600m", {"device": device}, "dedicated MT model"),
    ]
    if device != "cpu":
        systems += [
            DemoSystem(
                "NLLB-200 1.3B (Meta)", "nllb-1.3b", {"device": device}, "dedicated MT model"
            ),
            DemoSystem(
                "Gemma 3 1B (Google, basic prompt)",
                "gemma3-1b",
                {"prompt": "basic", "device": device},
                "chat LLM; gated, needs an HF_TOKEN secret",
            ),
        ]
    return tuple(systems)


DEMO_SYSTEMS = demo_systems("cpu")


class ModelPool:
    """Loads demo systems on first use and keeps them; a system that fails to load reports why."""

    def __init__(
        self,
        systems: Sequence[DemoSystem] = DEMO_SYSTEMS,
        loader: Callable[..., Translator] = get_system,
    ) -> None:
        self.systems = {s.label: s for s in systems}
        self._loader = loader
        self._models: dict[str, Translator] = {}
        self._errors: dict[str, str] = {}
        self._locks = {label: threading.Lock() for label in self.systems}

    @property
    def labels(self) -> list[str]:
        return list(self.systems)

    def get(self, label: str) -> Translator | None:
        """The loaded system, or ``None`` if it could not be loaded (see :meth:`error`)."""
        with self._locks[label]:
            if label not in self._models and label not in self._errors:
                spec = self.systems[label]
                try:
                    self._models[label] = self._loader(spec.system, **spec.options)
                except Exception as exc:  # shown in the UI instead of crashing the app
                    self._errors[label] = f"{type(exc).__name__}: {exc}"
            return self._models.get(label)

    def error(self, label: str) -> str | None:
        return self._errors.get(label)

    def warm_up(self) -> None:
        """Load every system now (call from a background thread at start-up)."""
        for label in self.systems:
            self.get(label)

    def translate(self, text: str, labels: Sequence[str]) -> list[list[str]]:
        """One row per chosen system: ``[system, Hindi output, seconds]``."""
        text = " ".join(text.split())
        if not text:
            return []
        if len(text) > MAX_INPUT_CHARS:
            raise ValueError(f"please enter at most {MAX_INPUT_CHARS} characters")
        rows = []
        for label in labels:
            model = self.get(label)
            if model is None:
                rows.append([label, f"(unavailable: {self.error(label)})", ""])
                continue
            started = time.perf_counter()
            try:
                output = model.translate([text])[0]
            except Exception as exc:
                rows.append([label, f"(error: {type(exc).__name__}: {exc})", ""])
                continue
            rows.append([label, output, f"{time.perf_counter() - started:.1f}"])
        return rows


def describe_check(check: dict[str, Any]) -> str:
    """A short, readable reason for one failed check."""
    name, detail = check["name"], check.get("detail", "")
    if name.startswith("expect:"):
        return "expected form missing"
    if name.startswith("forbid:"):
        return f"wrong form: {detail}" if detail else "wrong form present"
    return f"{name}: {detail}" if detail else name


class StressExplorer:
    """Saved stress-suite outputs of every system, browsable case by case."""

    def __init__(self, runs: Sequence[dict[str, Any]], cases: Sequence[Case]) -> None:
        self.runs = sorted(runs, key=lambda r: (-r["summary"]["passed"], label_of(r)))
        self.cases = {case.id: case for case in cases}
        self._results = {
            label_of(run): {item["id"]: item for item in run["cases"]} for run in self.runs
        }

    @classmethod
    def load(cls, results_dir: str | Path, cases_dir: str | Path) -> StressExplorer:
        return cls(load_runs(Path(results_dir)), load_cases([cases_dir]))

    @property
    def categories(self) -> list[str]:
        return sorted({case.category for case in self.cases.values()})

    def case_ids(self, category: str) -> list[str]:
        return [cid for cid, case in self.cases.items() if case.category == category]

    def overview(self) -> list[list[str]]:
        """``[system, all cases, minimal pairs]`` per system, best first."""
        rows = []
        for run in self.runs:
            s = run["summary"]
            pairs = s["pairs"]
            rows.append(
                [
                    label_of(run),
                    f"{s['passed']}/{s['cases']} ({s['passed'] / s['cases']:.0%})",
                    f"{pairs['both_passed']}/{pairs['pairs']}",
                ]
            )
        return rows

    def case_markdown(self, case_id: str) -> str:
        case = self.cases[case_id]
        lines = [f"**English:** {case.source}", ""]
        if case.note:
            lines += [f"**What it tests:** {case.note}", ""]
        if case.example:
            lines += [f"**A correct translation:** {case.example}", ""]
        if case.counter:
            lines += [f"**A wrong one:** {case.counter[0]}", ""]
        if case.pair:
            partner = [c for c in self.cases.values() if c.pair == case.pair and c.id != case_id]
            if partner:
                lines.append(f"*Paired with* `{partner[0].id}`: {partner[0].source}")
        return "\n".join(lines).strip()

    def case_rows(self, case_id: str) -> list[list[str]]:
        """``[system, output, result, why]`` for every system that ran this case."""
        rows = []
        for label, results in self._results.items():
            item = results.get(case_id)
            if item is None:
                continue
            # Several expected forms can be missing at once; say so once.
            failed = dict.fromkeys(describe_check(c) for c in item["checks"] if not c["passed"])
            rows.append(
                [label, item["output"], "pass" if item["passed"] else "FAIL", "; ".join(failed)]
            )
        return rows
