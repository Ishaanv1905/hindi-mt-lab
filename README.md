# hindi-mt-stress-test

[![CI](https://github.com/Ishaanv1905/hindi-mt-stress-test/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/hindi-mt-stress-test/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Demo: Hugging Face Space](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow.svg)](https://huggingface.co/spaces/ish05/hindi-mt-stress-test)

Behavioural stress tests and benchmarks for English→Hindi machine translation: dedicated
translation models, small open LLMs and a Transformer trained from scratch, tested on the errors
a Hindi reader actually notices.

I built it as a learning project: to understand the Transformer by implementing and training one
from scratch, and to learn how to compare translation systems fairly and test them for specific
errors rather than by one score.

![Stress-suite pass rate by category and system](results/plots/stress_heatmap.png)

## Why

BLEU on a news test set says little about the mistakes users notice: "the doctor… she" turned
masculine, तुम used for a customer, a number dropped, an idiom translated word for word. This
project writes those cases as **126 tests with automatic pass/fail checks**, many of them in
minimal pairs, and measures which systems fail where, next to the usual corpus metrics with confidence intervals.

A stress case is a few lines of YAML:

```yaml
- id: gender-01f
  category: gender
  pair: g01                 # the same sentence with "he" is gender-01m
  source: "The doctor said that she will come tomorrow."
  expect: ['{FUT_F}|{START}वाली{END}']           # feminine future: आएगी / आएंगी …
  forbid: ['{FUT_M}|{START}(?:वाला|वाले){END}']  # masculine future: the classic failure
  example: "डॉक्टर ने कहा कि वह कल आएंगी।"
  counter: ["डॉक्टर ने कहा कि वह कल आएंगे।"]
```

Every case also runs generic checks (non-empty output, mostly Devanagari, every number kept,
sensible length, no repetition loops), and `hindimt validate` proves each case passes its own
`example` and fails its `counter` examples before any system is scored.

## What it does

- **Stress suite:** 126 cases in 10 categories (gender, formality, numbers, negation, named
  entities, idioms, word sense, Hinglish input, questions, robustness), 26 of them minimal
  pairs. A pair counts only if **both** sides pass, so always guessing one gender scores zero.
- **Corpus benchmark:** BLEU, chrF and chrF++ on a fixed, seeded 500-sentence sample of the
  IIT Bombay test set, with 95% bootstrap intervals and a paired bootstrap test
  (`hindimt compare`) for "is A really better than B?".
- **One interface for every system:** NLLB-200, IndicTrans2, chat LLMs (Qwen2.5, Gemma 3,
  Llama 3.2) with versioned prompts, and the from-scratch Transformer, all decoding greedily
  with the same output cap. Every results file records the model commit, prompt hash, decoding
  settings, device, dtype, package versions, parameter count and throughput.
- **A Transformer written from scratch** in PyTorch (attention, masks, KV cache, beam search),
  trained on Kaggle and published on Hugging Face.
- **Generated reporting:** the tables and charts below are written by `hindimt report` from
  the files in `results/`; no number in them is typed by hand.
- **A demo** that translates with the scratch Transformer, NLLB and Gemma 3 side by side and
  lets you browse every system's saved stress-test output.

## Key findings

The tables below are the evidence; these are the patterns in them.

- **Dedicated translation models lead, but the two kinds of test disagree on which one.**
  IndicTrans2 has the best corpus scores: both sizes beat NLLB-200 1.3B by 1.7–1.9 BLEU,
  significant in a paired bootstrap test, and the distilled 200M model is statistically level
  with the 1B one. On the stress suite NLLB-200 1.3B passes the most cases (102/126, against
  95 for IndicTrans2-1B) and ties or leads in every category except idioms (Gemma 3 leads),
  word sense and Hinglish (IndicTrans2 leads; the 1B model passes 7 of 8 Hinglish cases).
  IndicTrans2's corpus lead may be partly home advantage (see *Limitations*).
- **A 61M-parameter model trained from scratch matches the best 1–3B LLM** on the stress suite
  and beats every LLM on BLEU and chrF. It was trained on the IIT Bombay training set, so part
  of its corpus-metric lead is a home advantage (see *Limitations*).
- **The detailed "guided" prompt hurts.** Spelling out rules for gender, formality, names and
  numbers lowers the stress pass rate of all four LLMs; small models often recite the rules
  instead of translating. Their corpus scores fall or stay within noise.
- **Gender errors lean masculine.** For the strongest systems, "she" sentences are rendered
  masculine far more often than "he" sentences are rendered feminine.
- **Idioms defeat almost everything.** NLLB-200 600M, both IndicTrans2 models and the scratch
  model translate them word for word ("It is raining cats and dogs" → बिल्लियों और कुत्तों की
  बारिश) and pass none; NLLB-200 1.3B and the chat LLMs get a few right, and no system passes
  half.
- **Sampling makes it worse.** For Qwen2.5-1.5B, the stress pass rate falls at every step from
  greedy decoding to temperature 1.0.

## Results

<!-- results:start -->
_Generated by `hindimt report` from the files in `results/`. Do not edit by hand._

### Stress suite

| System | All cases | Minimal pairs | gender | formality | numbers | negation | entities | idioms | word_sense | code_mixed | questions | robustness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `nllb-1.3b` | 81% (102/126) | 73% (19/26) | 82% | 90% | 100% | 100% | 90% | 25% | 86% | 50% | 100% | 100% |
| `indictrans2-1b` | 75% (95/126) | 69% (18/26) | 76% | 70% | 92% | 100% | 70% | 0% | 93% | 88% | 100% | 83% |
| `nllb-600m` | 75% (94/126) | 62% (16/26) | 79% | 90% | 100% | 100% | 80% | 0% | 79% | 25% | 100% | 100% |
| `indictrans2-200m` | 74% (93/126) | 65% (17/26) | 74% | 80% | 92% | 100% | 70% | 0% | 93% | 62% | 100% | 83% |
| `scratch-transformer` | 63% (79/126) | 46% (12/26) | 68% | 70% | 62% | 89% | 50% | 0% | 71% | 62% | 100% | 67% |
| `gemma3-1b-basic` | 62% (78/126) | 42% (11/26) | 61% | 80% | 85% | 67% | 20% | 42% | 71% | 62% | 67% | 67% |
| `gemma3-1b-guided` | 52% (65/126) | 27% (7/26) | 53% | 70% | 54% | 33% | 40% | 42% | 57% | 62% | 50% | 50% |
| `llama3.2-1b-basic` | 45% (57/126) | 35% (9/26) | 58% | 40% | 77% | 33% | 40% | 17% | 36% | 25% | 17% | 67% |
| `qwen2.5-3b-basic` | 43% (54/126) | 50% (13/26) | 68% | 40% | 69% | 33% | 0% | 8% | 43% | 12% | 67% | 0% |
| `qwen2.5-3b-guided` | 40% (50/126) | 35% (9/26) | 58% | 30% | 69% | 33% | 10% | 25% | 36% | 12% | 50% | 0% |
| `qwen2.5-1.5b-basic` | 38% (48/126) | 31% (8/26) | 55% | 70% | 54% | 44% | 10% | 8% | 21% | 0% | 50% | 17% |
| `qwen2.5-1.5b-basic-t0.2` | 33% (42/126) | 15% (4/26) | 42% | 60% | 54% | 56% | 10% | 0% | 21% | 0% | 50% | 17% |
| `llama3.2-1b-guided` | 30% (38/126) | 4% (1/26) | 32% | 40% | 54% | 33% | 10% | 33% | 36% | 12% | 17% | 0% |
| `qwen2.5-1.5b-basic-t0.7` | 27% (34/126) | 15% (4/26) | 37% | 50% | 54% | 33% | 0% | 0% | 7% | 0% | 50% | 17% |
| `qwen2.5-1.5b-guided` | 25% (32/126) | 15% (4/26) | 32% | 60% | 62% | 33% | 0% | 0% | 0% | 0% | 50% | 0% |
| `qwen2.5-1.5b-basic-t1` | 22% (28/126) | 4% (1/26) | 29% | 50% | 38% | 11% | 0% | 0% | 21% | 0% | 50% | 0% |

*Minimal pairs* counts pairs (she/he, two senses of one word) where **both** cases pass, so a system that always guesses one side scores 0 there.

![Pass rate by category and system](results/plots/stress_heatmap.png)

### Gender

| System | she: correct | he: correct | she → masculine | he → feminine |
|---|---|---|---|---|
| `nllb-1.3b` | 79% (15/19) | 84% (16/19) | 11% (2/19) | 0% (0/19) |
| `indictrans2-1b` | 63% (12/19) | 89% (17/19) | 26% (5/19) | 0% (0/19) |
| `nllb-600m` | 63% (12/19) | 95% (18/19) | 32% (6/19) | 0% (0/19) |
| `indictrans2-200m` | 58% (11/19) | 89% (17/19) | 32% (6/19) | 0% (0/19) |
| `scratch-transformer` | 47% (9/19) | 89% (17/19) | 42% (8/19) | 0% (0/19) |
| `gemma3-1b-basic` | 42% (8/19) | 79% (15/19) | 42% (8/19) | 0% (0/19) |
| `gemma3-1b-guided` | 26% (5/19) | 79% (15/19) | 42% (8/19) | 0% (0/19) |
| `llama3.2-1b-basic` | 53% (10/19) | 63% (12/19) | 16% (3/19) | 5% (1/19) |
| `qwen2.5-3b-basic` | 68% (13/19) | 68% (13/19) | 5% (1/19) | 0% (0/19) |
| `qwen2.5-3b-guided` | 58% (11/19) | 58% (11/19) | 11% (2/19) | 11% (2/19) |
| `qwen2.5-1.5b-basic` | 58% (11/19) | 53% (10/19) | 0% (0/19) | 5% (1/19) |
| `qwen2.5-1.5b-basic-t0.2` | 47% (9/19) | 37% (7/19) | 0% (0/19) | 11% (2/19) |
| `llama3.2-1b-guided` | 11% (2/19) | 53% (10/19) | 26% (5/19) | 0% (0/19) |
| `qwen2.5-1.5b-basic-t0.7` | 32% (6/19) | 42% (8/19) | 11% (2/19) | 5% (1/19) |
| `qwen2.5-1.5b-guided` | 32% (6/19) | 32% (6/19) | 5% (1/19) | 5% (1/19) |
| `qwen2.5-1.5b-basic-t1` | 11% (2/19) | 47% (9/19) | 11% (2/19) | 0% (0/19) |

If errors were random, the last two columns would be similar. A much larger *she → masculine* rate means the system defaults to the masculine form.

![Gender errors by direction](results/plots/gender_bias.png)

### Generic check failures

| System | non_empty | script | numbers | length | repetition |
|---|---|---|---|---|---|
| `nllb-1.3b` | 0 | 0 | 0 | 1 | 0 |
| `indictrans2-1b` | 0 | 0 | 1 | 0 | 0 |
| `nllb-600m` | 0 | 2 | 0 | 0 | 0 |
| `indictrans2-200m` | 0 | 0 | 1 | 0 | 0 |
| `scratch-transformer` | 0 | 0 | 1 | 0 | 0 |
| `gemma3-1b-basic` | 0 | 4 | 0 | 0 | 0 |
| `gemma3-1b-guided` | 0 | 2 | 2 | 2 | 0 |
| `llama3.2-1b-basic` | 0 | 1 | 1 | 6 | 0 |
| `qwen2.5-3b-basic` | 0 | 1 | 2 | 0 | 0 |
| `qwen2.5-3b-guided` | 0 | 3 | 2 | 3 | 1 |
| `qwen2.5-1.5b-basic` | 0 | 1 | 1 | 5 | 4 |
| `qwen2.5-1.5b-basic-t0.2` | 0 | 3 | 2 | 0 | 0 |
| `llama3.2-1b-guided` | 0 | 1 | 2 | 12 | 3 |
| `qwen2.5-1.5b-basic-t0.7` | 0 | 2 | 2 | 1 | 0 |
| `qwen2.5-1.5b-guided` | 0 | 0 | 4 | 8 | 6 |
| `qwen2.5-1.5b-basic-t1` | 0 | 3 | 3 | 7 | 0 |

Number of stress cases (out of each run's total) failing each check.

### Corpus metrics

| System | Test set | BLEU | chrF | chrF++ | Params | Sentences/s |
|---|---|---|---|---|---|---|
| `indictrans2-1b` | iitb-test (500) | 25.1 [23.6, 26.6] | 52.3 [51.1, 53.4] | 50.2 [48.9, 51.4] | 1.12B | 1.9 |
| `indictrans2-200m` | iitb-test (500) | 24.8 [23.3, 26.4] | 52.3 [51.0, 53.5] | 50.1 [48.9, 51.4] | 212M | 8.3 |
| `nllb-1.3b` | iitb-test (500) | 23.1 [21.7, 24.6] | 50.7 [49.5, 51.9] | 48.7 [47.5, 49.9] | 1.37B | 5.3 |
| `nllb-600m` | iitb-test (500) | 21.7 [20.3, 23.2] | 49.5 [48.3, 50.6] | 47.4 [46.2, 48.6] | 615M | 0.4 |
| `scratch-transformer` | iitb-test (500) | 16.4 [15.2, 17.7] | 44.2 [43.1, 45.3] | 42.0 [40.9, 43.1] | 61M | 73.3 |
| `gemma3-1b-basic` | iitb-test (500) | 12.4 [11.3, 13.4] | 38.4 [37.2, 39.5] | 36.5 [35.3, 37.6] | 1.00B | 4.2 |
| `gemma3-1b-guided` | iitb-test (500) | 9.4 [8.4, 10.4] | 33.4 [32.2, 34.5] | 31.4 [30.3, 32.6] | 1.00B | 1.7 |
| `llama3.2-1b-basic` | iitb-test (500) | 8.0 [7.2, 8.8] | 33.0 [32.0, 34.0] | 30.9 [29.8, 31.9] | 1.24B | 1.2 |
| `qwen2.5-3b-basic` | iitb-test (500) | 4.5 [3.9, 5.2] | 27.3 [26.6, 28.1] | 25.3 [24.6, 26.1] | 3.09B | 0.3 |
| `qwen2.5-3b-guided` | iitb-test (500) | 4.4 [3.8, 5.1] | 26.5 [25.6, 27.4] | 24.4 [23.5, 25.3] | 3.09B | 0.2 |
| `llama3.2-1b-guided` | iitb-test (500) | 4.3 [3.6, 5.0] | 23.9 [22.8, 25.0] | 21.8 [20.8, 22.9] | 1.24B | 0.5 |
| `qwen2.5-1.5b-basic-t0.2` | iitb-test (500) | 2.8 [2.2, 3.3] | 21.6 [20.9, 22.4] | 19.9 [19.1, 20.6] | 1.54B | 0.6 |
| `qwen2.5-1.5b-basic` | iitb-test (500) | 2.3 [1.9, 2.8] | 20.9 [20.1, 21.7] | 19.2 [18.4, 19.9] | 1.54B | 0.5 |
| `qwen2.5-1.5b-basic-t0.7` | iitb-test (500) | 1.6 [1.2, 2.1] | 20.1 [19.6, 20.7] | 18.0 [17.5, 18.6] | 1.54B | 0.7 |
| `qwen2.5-1.5b-guided` | iitb-test (500) | 1.9 [1.5, 2.4] | 19.4 [18.7, 20.1] | 17.6 [17.0, 18.3] | 1.54B | 0.4 |
| `qwen2.5-1.5b-basic-t1` | iitb-test (500) | 0.9 [0.6, 1.2] | 17.7 [17.2, 18.2] | 15.5 [15.1, 16.0] | 1.54B | 0.6 |

Brackets are 95% bootstrap intervals (1000 resamples). Overlapping intervals do not rank systems; use `hindimt compare` for a paired test. Throughput is measured on uncached translations only.
<!-- results:end -->

## How it works

```mermaid
flowchart LR
    Y[stress_tests/*.yaml] --> S[suite: generic + case checks]
    D[IIT Bombay test set] --> C[corpus: BLEU / chrF / chrF++<br/>bootstrap CIs]
    subgraph Systems [system registry]
        N[NLLB-200]
        I[IndicTrans2]
        L[Qwen2.5 / Gemma 3 / Llama 3.2<br/>versioned prompts]
        T[scratch Transformer]
    end
    Systems --> W[cache + timing wrappers]
    W --> S
    W --> C
    S --> R[(results/*.json)]
    C --> R
    R --> P[hindimt report]
    P --> M[README tables + plots]
    R --> G[Gradio demo]
```

- **Systems** register themselves by name (`hindimt systems` lists them) and load lazily, so
  listing them never imports torch. Each one exposes `translate(texts)` and a `config` dict;
  the config's hash keys a JSONL translation cache, so changing the model, prompt or decoding
  settings starts a fresh cache.
- **LLM outputs** go through the model's own chat template, with the checkpoint's sampling
  defaults replaced by neutral ones, and a small cleaner keeps only the translation line.
  Outputs that hit the length cap are counted and reported.
- **Corpus runs** store the system outputs and a fingerprint of the sentences, never the
  references, and `compare` refuses to compare runs on different sentences.

### The from-scratch Transformer

[`src/hindimt/scratch/`](src/hindimt/scratch) is a complete training pipeline written without
`nn.Transformer` or Hugging Face model classes:

- **Data:** cleans the 1.65M IIT Bombay training pairs (deduplication, script and length
  filters) and removes every sentence that appears in the test or validation sets or the stress
  suite.
- **Model:** pre-norm encoder–decoder, 6 + 6 layers, d_model 512, 8 heads, a joint 32k
  SentencePiece vocabulary with tied embeddings (60.5M parameters); hand-written attention,
  tested against PyTorch's fused kernel.
- **Training:** token-budget batches, AdamW with inverse-square-root warmup, label smoothing,
  fp16 mixed precision, checkpoints that resume across 12-hour Kaggle sessions, and the best
  model kept by validation chrF.
- **Decoding:** greedy, sampling and beam search, all with a KV cache.

The weights are on Hugging Face as
[`ish05/hindimt-scratch-transformer`](https://huggingface.co/ish05/hindimt-scratch-transformer)
(CC BY-NC 4.0, inherited from the training data); the training log is in
[`results/scratch/`](results/scratch).

## Demo

**Live:** [huggingface.co/spaces/ish05/hindi-mt-stress-test](https://huggingface.co/spaces/ish05/hindi-mt-stress-test)
(a free ZeroGPU Space: it sleeps when idle, so the first visit can take a few minutes to wake,
and a daily GPU quota applies).

![The Translate tab: four systems translate the same sentence](docs/demo-translate.png)

- **Translate:** the scratch Transformer, NLLB-200 600M and 1.3B, and Gemma 3 1B (the best
  LLM here) side by side. The other LLMs, and IndicTrans2, which needs an older transformers
  than Gradio allows, appear only in the next tab.
- **Stress tests:** pick any case and see every system's saved output, pass or fail, and why.

![The Stress tests tab: every system's output for a Hinglish case, with pass or fail and why](docs/demo-stress-tests.png)

Run it locally with `pip install -e ".[models,demo]"` and `python app/app.py` (on a CPU it
offers only the scratch Transformer and NLLB-200 600M).

## Getting started

Requires Python 3.10+. Models download from the Hugging Face Hub on first use; the gated ones
(Gemma 3, Llama 3.2, IndicTrans2) need their licence accepted and `HF_TOKEN` set.

```bash
git clone https://github.com/Ishaanv1905/hindi-mt-stress-test.git
cd hindi-mt-stress-test
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[models,data,plots]"

hindimt systems                                     # what can be evaluated
hindimt translate -s nllb-600m "The doctor said that she will come tomorrow."
hindimt translate -s scratch-transformer -o source=ish05/hindimt-scratch-transformer "How are you?"
hindimt check "The doctor said that she will come tomorrow." "डॉक्टर ने कहा कि वह कल आएगा।" --forbid "{FUT_M}"

hindimt stress -s nllb-600m                         # stress suite -> results/stress/
python scripts/download_data.py                     # IIT Bombay test set (CC BY-NC 4.0)
hindimt corpus -s nllb-600m --limit 500             # BLEU/chrF/chrF++ -> results/corpus/
hindimt compare results/corpus/nllb-600m.json results/corpus/scratch-transformer.json
hindimt report --update-readme                      # regenerate the tables and plots
```

LLMs take `--prompt basic|guided` and `--temperature`; any system option goes through
`-o KEY=VALUE` (for example `-o num_beams=4`). IndicTrans2 needs the `indictrans` extra,
which installs on Linux and macOS only and pins transformers 4.x (its model code predates
transformers 5).

**GPU runs.** [`notebooks/gpu_runs.ipynb`](notebooks/gpu_runs.ipynb) runs the LLMs and the
larger translation models on a Kaggle or Colab T4 and zips `results/` for download;
[`notebooks/train_scratch.ipynb`](notebooks/train_scratch.ipynb) trains the scratch Transformer
on Kaggle, resuming from the previous session's checkpoint.

## Project structure

```text
src/hindimt/
  cli.py            the hindimt command
  checks.py         generic and per-case checks (regex macros for Hindi morphology)
  suite.py          load, validate and run the stress cases
  corpus.py         corpus runs and paired comparisons
  metrics.py        BLEU / chrF / chrF++ with bootstrap intervals
  report.py         results/*.json -> tables, plots and the README section
  prompts/          versioned LLM prompts (basic, guided)
  systems/          NLLB, IndicTrans2, chat LLMs, the scratch model, and the registry
  scratch/          data prep, tokenizer, model, decoding, training, Hub upload
  demo.py           demo logic (model pool, stress-results explorer)
stress_tests/       the 126 cases, one YAML file per category
results/            committed results JSON, summary and plots
app/app.py          Gradio demo
docs/               README screenshots
notebooks/          Kaggle/Colab GPU runs and scratch training
scripts/            dataset download, Space deployment
tests/              pytest suite (fakes stand in for every model)
```

## Testing

```bash
pip install -e ".[dev,models]"
pytest          # no model downloads: fake tokenizers and models stand in
ruff check . && ruff format --check .
```

CI runs lint and the full test suite on Python 3.10 and 3.12, including a small
train → resume → export → translate cycle of the scratch Transformer on CPU.

## Limitations

- **The suite is small.** 126 cases, 6–38 per category: one case moves a category's rate by
  up to 17 points. Treat category differences of a case or two as noise.
- **Checks look for key words.** A case passes if the expected form is present and the wrong
  one absent, so a garbled sentence that contains the right word can still pass. The generic
  checks catch the worst cases (wrong script, repetition), not fluency.
- **Some systems have a home advantage on the corpus metrics.** The scratch model was trained
  on the IIT Bombay training set and is scored on the IIT Bombay test set; exact overlaps were
  removed, but the domain matches. IndicTrans2 probably shares part of this advantage: its
  training data (BPCC) builds on Samanantar, which includes the IIT Bombay corpus. I have not
  checked whether NLLB's or the LLMs' training data includes it.
- **Some choices were made after seeing outputs.** After the first NLLB run, the checks were
  revised because they rejected six correct translations: the numbers check now accepts
  spelled-out numbers, and four cases accept more phrasings. After the first GPU run, the LLM
  output cleaner was fixed because it dropped translations that followed an introduction line.
  All affected runs were rescored or redone.
- **The guided prompt** was written with knowledge of the test categories; that is its point
  (does telling the model the rules help?), but it is not a blind prompt.
- **The temperature sweep** covers one model with one seed.
- **IndicTrans2 ran without the KV cache.** Its checkpoint code needs transformers 4.x and
  crashes there when generation reuses past keys and values, so it decodes with
  `use_cache=False`. The cache only speeds decoding up, so the translations should be
  unaffected, but its throughput is lower than it could be.
- **Precision and hardware differ.** NLLB-600M ran on a CPU in float32; the GPU runs used
  bfloat16 on a T4. Throughput numbers are comparable only within a device.
- **BLEU uses sacreBLEU's 13a tokenizer,** which does not split the Hindi danda (।); chrF is
  unaffected. One reference translation per sentence.

## Roadmap

- QLoRA fine-tuning of a small LLM on IIT Bombay pairs, to see how much of the gap to the
  dedicated models it closes.
- More cases per category, and a second annotator for the expected forms.

## License and acknowledgements

Code: MIT, see [LICENSE](LICENSE). The scratch Transformer's weights are CC BY-NC 4.0, like
the data they were trained on; per-sentence corpus outputs are not committed for the same
reason.

- [IIT Bombay English–Hindi corpus](https://huggingface.co/datasets/cfilt/iitb-english-hindi)
  (CFILT, IIT Bombay), CC BY-NC 4.0
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (Meta AI)
- [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) and
  [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit) (AI4Bharat)
- [Qwen2.5](https://huggingface.co/Qwen), [Gemma 3](https://huggingface.co/google) and
  [Llama 3.2](https://huggingface.co/meta-llama), each under its own licence
- [sacreBLEU](https://github.com/mjpost/sacrebleu) for BLEU and chrF

The project grew out of a course assignment comparing English→Hindi translation systems; this
repository is a from-scratch rewrite.
