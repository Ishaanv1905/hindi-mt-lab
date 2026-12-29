"""Demo logic: the model pool and the stress-results explorer. Gradio itself is not needed."""

import json
from pathlib import Path

import pytest

from hindimt.demo import (
    DEMO_SYSTEMS,
    ModelPool,
    StressExplorer,
    demo_systems,
    describe_check,
)
from hindimt.suite import build_results, load_cases, run_suite
from hindimt.systems import available_systems
from hindimt.systems.echo import TableTranslator

ROOT = Path(__file__).resolve().parent.parent


def test_demo_systems_are_registered():
    names = {spec.name for spec in available_systems()}
    assert {s.system for s in DEMO_SYSTEMS} <= names
    gpu = demo_systems("cuda")
    assert {s.system for s in gpu} <= names
    assert len(gpu) > len(DEMO_SYSTEMS)
    assert all(s.options["device"] == "cuda" for s in gpu)


class Upper:
    def __init__(self):
        self.name = "upper"
        self.config = {"system": "upper"}

    def translate(self, texts):
        return [t.upper() for t in texts]


def fake_loader(name, **options):
    if name == "broken":
        raise ImportError("needs a package")
    return Upper()


def make_pool():
    from hindimt.demo import DemoSystem

    return ModelPool(
        [DemoSystem("Good", "good", {}, ""), DemoSystem("Broken", "broken", {}, "")],
        loader=fake_loader,
    )


def test_pool_translates_and_reports_systems_that_fail_to_load():
    pool = make_pool()
    rows = pool.translate("  hello   world ", ["Good", "Broken"])
    assert rows[0][:2] == ["Good", "HELLO WORLD"]
    assert rows[1] == ["Broken", "(unavailable: ImportError: needs a package)", ""]
    assert pool.translate("   ", ["Good"]) == []
    with pytest.raises(ValueError):
        pool.translate("x" * 501, ["Good"])


def test_pool_loads_each_system_once():
    calls = []

    def loader(name, **options):
        calls.append(name)
        return Upper()

    from hindimt.demo import DemoSystem

    pool = ModelPool([DemoSystem("A", "a", {}, "")], loader=loader)
    pool.warm_up()
    pool.translate("hi", ["A"])
    assert calls == ["a"]


def test_describe_check():
    assert describe_check({"name": "expect:{FUT_F}", "passed": False}) == "expected form missing"
    forbid = {"name": "forbid:x", "passed": False, "detail": "matched 'आएगा'"}
    assert describe_check(forbid) == "wrong form: matched 'आएगा'"
    assert describe_check({"name": "script", "passed": False, "detail": "40% Devanagari"}) == (
        "script: 40% Devanagari"
    )


@pytest.fixture
def explorer(tmp_path):
    cases = load_cases([ROOT / "stress_tests"])
    good = {c.source: c.example for c in cases}
    runs = []
    for label, table in (("good", good), ("echo", {c.source: c.source for c in cases})):
        system = TableTranslator(table, name=label)
        runs.append({"label": label, **build_results(system, run_suite(system, cases))})
    results = tmp_path / "stress"
    results.mkdir()
    for run in runs:
        (results / f"{run['label']}.json").write_text(json.dumps(run, ensure_ascii=False), "utf-8")
    return StressExplorer.load(results, ROOT / "stress_tests"), cases


def test_explorer_lists_cases_and_outputs(explorer):
    explorer, cases = explorer
    assert "gender" in explorer.categories
    ids = explorer.case_ids("gender")
    assert ids and all(i.startswith("gender") for i in ids)
    rows = explorer.case_rows("gender-01f")
    assert [r[0] for r in rows] == ["good", "echo"]  # best system first
    assert rows[0][2] == "pass" and rows[1][2] == "FAIL"
    assert rows[1][3]  # the reason is shown
    for case in cases:  # each reason appears once, even when several checks give it
        for row in explorer.case_rows(case.id):
            reasons = row[3].split("; ")
            assert len(reasons) == len(set(reasons)), (case.id, row)
    text = explorer.case_markdown("gender-01f")
    assert "The doctor said that she will come tomorrow." in text
    assert "gender-01m" in text  # its pair
    overview = explorer.overview()
    assert overview[0][0] == "good"
    assert overview[0][1].startswith(f"{len(cases)}/{len(cases)}")
