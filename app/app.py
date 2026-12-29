"""Gradio demo: translate with two systems side by side, and browse the stress-test results.

Run locally:   pip install -e ".[models,demo]"  then  python app/app.py
On a Space:    deployed by scripts/deploy_space.py (this file becomes the Space's app.py).
"""

from __future__ import annotations

import threading
from pathlib import Path

import gradio as gr

from hindimt.demo import MAX_INPUT_CHARS, SCRATCH_REPO, ModelPool, StressExplorer

HERE = Path(__file__).resolve().parent
# In the repository the data sits one level up; on the Space it sits next to this file.
ROOT = HERE if (HERE / "stress_tests").is_dir() else HERE.parent
REPO_URL = "https://github.com/Ishaanv1905/hindi-mt-stress-test"

EXAMPLES = [
    "The doctor said that she will come tomorrow.",
    "Please submit your documents by Friday.",
    "The exam was a piece of cake.",
    "He sat on the bank of the river.",
    "Kal meeting hai, please time pe aana.",
    "The ticket costs ₹2,500 and the train leaves at 7:45 am.",
]

pool = ModelPool()
explorer = StressExplorer.load(ROOT / "results" / "stress", ROOT / "stress_tests")


def translate(text: str, labels: list[str]) -> list[list[str]]:
    if not labels:
        raise gr.Error("Choose at least one system.")
    try:
        return pool.translate(text, labels)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def pick_category(category: str):
    ids = explorer.case_ids(category)
    return gr.update(choices=ids, value=ids[0] if ids else None)


def show_case(case_id: str | None):
    if not case_id:
        return "", []
    return explorer.case_markdown(case_id), explorer.case_rows(case_id)


with gr.Blocks(title="English→Hindi MT stress test") as demo:
    gr.Markdown(
        "# English→Hindi translation stress test\n"
        "Compare dedicated translation models with a Transformer trained from scratch, and see "
        f"where each system fails on 126 targeted test cases. Code and results: [{REPO_URL}]"
        f"({REPO_URL})."
    )

    with gr.Tab("Translate"):
        gr.Markdown(
            "These run on a free CPU, so each model loads on first use (up to a minute) and "
            "translates in a few seconds. The LLMs and IndicTrans2 can't run here: see their "
            "saved outputs in the *Stress tests* tab. Decoding is greedy for every system, as "
            "in the results."
        )
        text = gr.Textbox(
            label="English",
            lines=3,
            max_length=MAX_INPUT_CHARS,
            placeholder="Type an English sentence…",
        )
        systems = gr.CheckboxGroup(pool.labels, value=pool.labels, label="Systems")
        button = gr.Button("Translate", variant="primary")
        output = gr.Dataframe(
            headers=["System", "Hindi", "Seconds"],
            datatype=["str", "str", "str"],
            wrap=True,
            interactive=False,
        )
        gr.Examples(EXAMPLES, inputs=text)
        button.click(translate, [text, systems], output)
        text.submit(translate, [text, systems], output)

    with gr.Tab("Stress tests"):
        gr.Markdown(
            "Saved outputs from the benchmark runs (`results/stress/`), including the LLMs that "
            "ran on a GPU. A case passes when the output has the expected form and none of the "
            "wrong ones, and passes the generic checks (Devanagari script, numbers kept, "
            "sensible length, no repetition loops). The checks look for key words, so a "
            "garbled sentence can still pass."
        )
        first_category = explorer.categories[0]
        first_case = explorer.case_ids(first_category)[0]
        with gr.Row():
            category = gr.Dropdown(explorer.categories, value=first_category, label="Category")
            case = gr.Dropdown(explorer.case_ids(first_category), value=first_case, label="Case")
        case_info = gr.Markdown(explorer.case_markdown(first_case))
        case_table = gr.Dataframe(
            value=explorer.case_rows(first_case),
            headers=["System", "Output", "Result", "Why it failed"],
            datatype=["str", "str", "str", "str"],
            wrap=True,
            interactive=False,
        )
        category.change(pick_category, category, case)
        case.change(show_case, case, [case_info, case_table])

    with gr.Tab("Overview"):
        gr.Markdown(
            "Stress-suite pass rates, best first. *Minimal pairs* counts pairs (she/he, two "
            "senses of one word) where both cases pass."
        )
        gr.Dataframe(
            value=explorer.overview(),
            headers=["System", "Cases passed", "Minimal pairs"],
            interactive=False,
        )
        gr.Markdown(
            f"The scratch Transformer's weights: [{SCRATCH_REPO}]"
            f"(https://huggingface.co/{SCRATCH_REPO}) (CC BY-NC 4.0)."
        )

if __name__ == "__main__":
    threading.Thread(target=pool.warm_up, daemon=True).start()
    demo.queue(default_concurrency_limit=1).launch()
