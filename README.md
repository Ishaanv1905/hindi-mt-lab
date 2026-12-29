# hindi-mt-lab

[![CI](https://github.com/Ishaanv1905/hindi-mt-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/hindi-mt-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Demo: Hugging Face Space](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow.svg)](https://huggingface.co/spaces/ish05/hindi-mt-lab)
[![Model: Hugging Face](https://img.shields.io/badge/model-Hugging%20Face-yellow.svg)](https://huggingface.co/ish05/hindimt-scratch-transformer)

**An English→Hindi machine translation lab: a Transformer implemented and trained from scratch,
benchmarked against NLLB-200, IndicTrans2 and four small open LLMs on standard corpus metrics
and on a behavioural test suite that targets the errors Hindi readers notice.**

The project covers the full workflow of a translation model: data cleaning, tokenizer
training, model implementation, GPU training, decoding, evaluation with confidence intervals,
and a deployed demo. Every system is evaluated through the same interface, and every result in
this README is generated from versioned results files.

**[Live demo](https://huggingface.co/spaces/ish05/hindi-mt-lab)**: translate a sentence with
four systems side by side, or browse every system's output on every test.

![Demo: four systems translate the same sentence](docs/demo-translate.png)

## Highlights

- **Transformer from scratch.** A 60.5M-parameter pre-norm encoder–decoder written in PyTorch
  without `nn.Transformer` or Hugging Face model classes, with its own SentencePiece tokenizer,
  mixed-precision training and beam search. Trained for 10 hours on one Kaggle T4 GPU, it
  passes more stress tests and scores higher BLEU than every 1–3B-parameter LLM evaluated.
- **Behavioural stress suite.** 126 test cases in 10 linguistic categories (gender agreement,
  formality, idioms, word sense, Hinglish and more), including 26 minimal pairs, each checked
  automatically with regular expressions over Hindi morphology.
- **Statistically grounded corpus evaluation.** BLEU, chrF and chrF++ (sacreBLEU) on a fixed
  500-sentence sample of the IIT Bombay test set, with 95% bootstrap confidence intervals and
  paired bootstrap significance tests.
- **Nine systems, sixteen runs.** Dedicated MT models, instruction-tuned LLMs and the scratch
  model behind one interface, plus two ablations: a rule-based "guided" prompt and a sampling
  temperature sweep.
- **Reproducible by construction.** Pinned model revisions, versioned prompts, greedy decoding,
  seeded sampling, and one results file per run recording the exact model, prompt, decoding
  settings, hardware and package versions.

## Contents

- [Motivation](#motivation)
- [Systems evaluated](#systems-evaluated)
- [Evaluation methodology](#evaluation-methodology)
- [Results](#results)
- [The scratch Transformer](#the-scratch-transformer)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License and acknowledgements](#license-and-acknowledgements)

## Motivation

English→Hindi translation fails in ways a single corpus score does not show:

- **Gender agreement.** Hindi uses one pronoun, वह, for "he" and "she"; gender appears only in
  verb and adjective endings (*she will come* = वह आएगी, *he will come* = वह आएगा). Systems
  that lose track of the subject tend to default to the masculine.
- **Honorifics.** Polite address needs आप, not the familiar तुम, although both mean "you".
- **Idioms and word sense.** "A piece of cake" means "easy"; a "bat" flying out of a cave is
  an animal, not a cricket bat.
- **Code-mixed input.** Much everyday Hindi is typed in Latin script and mixed with English
  ("Hinglish").

Metrics such as BLEU measure n-gram overlap with a reference translation. A wrong gender
ending changes one word, barely moves the score, and is still an obvious error to a reader.
The project therefore pairs corpus metrics with targeted behavioural tests, in the spirit of
[CheckList](https://aclanthology.org/2020.acl-main.442/)-style testing of NLP models.

## Systems evaluated

| System | Type | Architecture | Parameters | Checkpoint |
|---|---|---|---|---|
| NLLB-200 600M / 1.3B | Dedicated MT (200 languages) | Encoder–decoder Transformer | 615M / 1.37B | `facebook/nllb-200-distilled-600M`, `-1.3B` |
| IndicTrans2 200M / 1B | Dedicated MT (22 Indic languages) | Encoder–decoder Transformer | 212M / 1.12B | `ai4bharat/indictrans2-en-indic-dist-200M`, `-1B` |
| Gemma 3 1B | Instruction-tuned LLM | Decoder-only Transformer | 1.00B | `google/gemma-3-1b-it` |
| Llama 3.2 1B | Instruction-tuned LLM | Decoder-only Transformer | 1.24B | `meta-llama/Llama-3.2-1B-Instruct` |
| Qwen2.5 1.5B / 3B | Instruction-tuned LLM | Decoder-only Transformer | 1.54B / 3.09B | `Qwen/Qwen2.5-1.5B-Instruct`, `-3B-Instruct` |
| Scratch Transformer | Dedicated MT (this project) | Encoder–decoder Transformer | 60.5M | [`ish05/hindimt-scratch-transformer`](https://huggingface.co/ish05/hindimt-scratch-transformer) |

Inference settings, identical across systems unless an ablation says otherwise:

- **Greedy decoding** (no sampling, beam size 1) with a 256-token output cap; capped outputs
  are counted and reported.
- **Pinned checkpoints:** every Hugging Face model is loaded at a fixed commit, recorded in
  the results file.
- **Zero-shot LLM prompting** through each model's own chat template, with a versioned prompt.
  Checkpoint-specific generation defaults (sampling, repetition penalties) are replaced with
  neutral ones, and a parser extracts the translation from the reply.
- **IndicTrans2** uses the official IndicTransToolkit pre- and post-processing.

## Evaluation methodology

### Behavioural stress suite

126 hand-written English sentences in [`stress_tests/`](stress_tests), one YAML file per
category:

| Category | Phenomenon tested | Example | Cases |
|---|---|---|---|
| Gender | Verb and adjective agreement with "she" / "he" | *The doctor said that she will come tomorrow.* | 38 |
| Formality | Honorific आप vs familiar तुम | *Dear customer, your account has been updated.* | 10 |
| Numbers | Times, dates, amounts and negatives kept exactly | *The train leaves at 7:45 pm on 12 March.* | 13 |
| Negation | "not", "never", "nobody" preserved | *I have never seen snow.* | 9 |
| Named entities | Names that are also common nouns | *Rose is my neighbour.* | 10 |
| Idioms | Meaning, not a literal translation | *The exam was a piece of cake.* | 12 |
| Word sense | Lexical ambiguity resolved by context | *A bat flew out of the cave.* | 14 |
| Code-mixed | Romanised Hindi mixed with English | *Kal meeting hai, please time pe aana.* | 8 |
| Questions | Interrogatives preserved | *Who left the door open?* | 6 |
| Robustness | Typos, capitals, chat spelling | *where r u going??* | 6 |

How a case is scored:

- **Case checks.** Each case lists `expect` patterns (forms that must appear) and `forbid`
  patterns (forms that must not), written as regular expressions with macros for Hindi
  morphology, such as `{FUT_F}` for feminine future-tense endings.
- **Generic checks.** Every output must also be non-empty, at least 60% Devanagari, keep every
  number (as digits or Hindi number words), stay within 0.4–3× the source length in words, and
  contain no repetition loop.
- **Minimal pairs.** 26 pairs differ in a single feature (she/he, two senses of one word). A
  pair passes only if both halves pass, so a system biased towards one side cannot score by
  chance.
- **Self-validation.** `hindimt validate` checks that every case accepts its reference
  `example` and rejects its `counter` examples before any system is scored.

Example outputs from the results:

| Source | System | Output | Result |
|---|---|---|---|
| The exam was a piece of cake. | NLLB-200 1.3B | परीक्षा एक आसान काम था। ("an easy task") | pass |
| The exam was a piece of cake. | IndicTrans2 1B | परीक्षा केक का एक टुकड़ा था। (literal) | fail |
| Rose is my neighbour. | NLLB-200 1.3B | रोज़ मेरी पड़ोसी है। (the name) | pass |
| Rose is my neighbour. | Scratch Transformer | गुलाब मेरा पड़ोसी है। (the flower) | fail |
| The doctor said that she will come tomorrow. | Gemma 3 1B | डॉक्टर ने कहा कि वह कल आएगा। (masculine) | fail |

<details>
<summary>Example case definition</summary>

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

</details>

### Corpus benchmark

- **Data:** a seeded random sample (seed 42) of 500 sentences from the 2,507-sentence
  [IIT Bombay English–Hindi](https://huggingface.co/datasets/cfilt/iitb-english-hindi) test
  set, identical for every system and verified by a fingerprint stored with each run.
- **Metrics:** corpus-level BLEU (13a tokenizer), chrF and chrF++ via sacreBLEU, with metric
  signatures stored in each results file. chrF scores character n-grams, so it gives partial
  credit for a correct stem with a wrong inflection, which suits a morphologically rich
  language like Hindi.
- **Uncertainty:** 95% confidence intervals from 1,000 bootstrap resamples of the sentences.
- **Significance:** `hindimt compare` runs a paired bootstrap test on two systems' outputs for
  the same sentences; every difference called significant in this README passed it.

## Results

<!-- results:start -->
<!-- Generated by `hindimt report --update-readme`. Do not edit by hand. -->

| System | Type | Stress tests passed | BLEU | chrF | Parameters |
|---|---|---|---|---|---|
| **NLLB-200 1.3B** | dedicated MT | 102 of 126 (81%) | 23.1 | 50.7 | 1.37B |
| **IndicTrans2 1B** | dedicated MT | 95 of 126 (75%) | 25.1 | 52.3 | 1.12B |
| **NLLB-200 600M** | dedicated MT | 94 of 126 (75%) | 21.7 | 49.5 | 615M |
| **IndicTrans2 200M** | dedicated MT | 93 of 126 (74%) | 24.8 | 52.3 | 212M |
| **Scratch Transformer** | scratch model (this project) | 79 of 126 (63%) | 16.4 | 44.2 | 61M |
| **Gemma 3 1B** | instruction-tuned LLM | 78 of 126 (62%) | 12.4 | 38.4 | 1.00B |
| **Llama 3.2 1B** | instruction-tuned LLM | 57 of 126 (45%) | 8.0 | 33.0 | 1.24B |
| **Qwen2.5 3B** | instruction-tuned LLM | 54 of 126 (43%) | 4.5 | 27.3 | 3.09B |
| **Qwen2.5 1.5B** | instruction-tuned LLM | 48 of 126 (38%) | 2.3 | 20.9 | 1.54B |

![Stress tests passed and BLEU score for each system](results/plots/overview.png)

Each row is a system's main run: greedy decoding and, for the LLMs, the basic prompt. BLEU and chrF are on 500 IIT Bombay test sentences. Per-category results, confidence intervals, throughput and the ablations are in [`results/summary.md`](results/summary.md).
<!-- results:end -->

### Key findings

- **Corpus metrics and behavioural tests rank the systems differently.** NLLB-200 1.3B passes
  the most stress tests (102/126), while IndicTrans2 leads on corpus metrics: both of its
  models beat NLLB-200 1.3B by 1.7–1.9 BLEU, significant under a paired bootstrap test. Part
  of that lead may be an in-domain advantage (see [Limitations](#limitations)).
- **Distillation costs IndicTrans2 nothing measurable.** The distilled 200M model is within
  0.2 BLEU of the 1B model (not significant) at a fifth of the size and about 4× the
  throughput.
- **A small dedicated model beats much larger general LLMs.** The 61M scratch Transformer
  passes 79 stress tests, level with Gemma 3 1B (78), and outscores every LLM on BLEU (16.4
  against at most 12.4; +4.0 over Gemma, significant) at 1/16 to 1/50 of their size. Its BLEU
  benefits from in-domain training data; the stress suite does not.
- **Explicit rules in the prompt hurt small LLMs.** A "guided" prompt listing eight
  translation rules lowered the stress pass rate of all four LLMs (Gemma 3 1B: 78 → 65,
  Llama 3.2 1B: 57 → 38).
- **Gender errors are asymmetric.** Errors on "she" sentences are mostly masculine renderings,
  while "he" sentences are almost never made feminine (NLLB-200 600M: 6/19 vs 0/19; scratch
  model: 8/19 vs 0/19).
- **Idioms are unsolved at this scale.** Four of the nine systems (NLLB-200 600M, both
  IndicTrans2 models and the scratch model) pass 0 of 12 idiom tests, mostly through literal
  translation; the best, Gemma 3 1B, passes 5.
- **Sampling degrades translation.** For Qwen2.5 1.5B, the stress pass rate falls with every
  step from greedy decoding (48) through temperatures 0.2, 0.7 and 1.0 (28).

Full results, with an explanation of every table: [`results/summary.md`](results/summary.md)
(per-category results, gender breakdown, confidence intervals, throughput and both ablations).

## The scratch Transformer

An encoder–decoder Transformer for English→Hindi, implemented in
[`src/hindimt/scratch/`](src/hindimt/scratch) using only basic PyTorch layers (`nn.Linear`,
`nn.Embedding`, `nn.LayerNorm`). Attention, masking, positional encodings and the layer stacks
are written by hand, and the attention is unit-tested against PyTorch's fused
`scaled_dot_product_attention`.

In brief, the **encoder** maps the English sentence to contextual vectors, and the **decoder**
generates Hindi one subword at a time, using **self-attention** over the Hindi generated so
far and **cross-attention** over the encoder output to decide what comes next.

| Component | Configuration |
|---|---|
| Layers | 6 encoder + 6 decoder, pre-norm (LayerNorm before each sub-layer) |
| Width | d_model 512, 8 attention heads, feed-forward 2048 (ReLU), dropout 0.1 |
| Positions | Fixed sinusoidal encodings |
| Vocabulary | Joint English–Hindi SentencePiece unigram model, 32,000 pieces |
| Embeddings | One matrix shared by encoder, decoder and output projection (weight tying) |
| Parameters | 60.5M |

Training:

- **Data:** the IIT Bombay training set (1.65M pairs), filtered to 1.35M by deduplication,
  script checks, length and length-ratio limits, and removal of every pair that overlaps the
  test set, the validation set or the stress suite.
- **Optimisation:** AdamW (β = 0.9, 0.98), peak learning rate 7e-4 with 4,000 warmup steps
  and inverse-square-root decay, label smoothing 0.1, gradient clipping at 1.0, and about 24k
  target tokens per update through token-budget batching and gradient accumulation.
- **Hardware:** fp16 mixed precision on one Kaggle T4 GPU for 10 hours (37k steps), with
  checkpoints that resume across Kaggle's session limit.
- **Model selection:** the checkpoint with the best validation chrF (step 28,000).

Decoding supports greedy search, temperature sampling and beam search with length
normalisation, all with a key-value cache. The trained weights, tokenizer and model card are
on Hugging Face as
[`ish05/hindimt-scratch-transformer`](https://huggingface.co/ish05/hindimt-scratch-transformer)
(CC BY-NC 4.0, inherited from the training data); the training log is in
[`results/scratch/`](results/scratch).

## Getting started

### Installation

Requires Python 3.10+. Models are downloaded from the Hugging Face Hub on first use; Gemma 3,
Llama 3.2 and IndicTrans2 are gated, so accept their licences and set `HF_TOKEN` first.

```bash
git clone https://github.com/Ishaanv1905/hindi-mt-lab.git
cd hindi-mt-lab
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[models,data,plots]"
```

Optional extras: `demo` (Gradio app), `dev` (tests and linting), and `indictrans`
(IndicTrans2; Linux and macOS only, and pinned to transformers 4.x because its remote model
code predates transformers 5).

### Usage

```bash
# Translate
hindimt systems                                # list registered systems
hindimt translate -s nllb-600m "The doctor said that she will come tomorrow."
hindimt translate -s scratch-transformer -o source=ish05/hindimt-scratch-transformer "How are you?"

# Evaluate
hindimt validate                               # check the stress cases themselves
hindimt stress -s nllb-600m                    # stress suite -> results/stress/
python scripts/download_data.py                # IIT Bombay data (CC BY-NC 4.0)
hindimt corpus -s nllb-600m --limit 500        # BLEU / chrF / chrF++ -> results/corpus/
hindimt compare results/corpus/nllb-600m.json results/corpus/scratch-transformer.json

# Report
hindimt report --update-readme                 # results/summary.md, charts, README table
```

- LLM options: `--prompt basic|guided` and `--temperature`.
- Any system option: `-o KEY=VALUE`, for example `-o num_beams=4`.
- Translations are cached per configuration hash, so reruns with the same settings cost
  nothing.

### GPU runs and training

- [`notebooks/gpu_runs.ipynb`](notebooks/gpu_runs.ipynb) runs the LLMs and larger MT models on
  a Kaggle or Colab T4 and packages `results/` for download.
- [`notebooks/train_scratch.ipynb`](notebooks/train_scratch.ipynb) prepares the data, trains
  the tokenizer and the model on Kaggle, resumes from the previous session's checkpoint, and
  uploads the result to the Hub.

### Demo

The [live demo](https://huggingface.co/spaces/ish05/hindi-mt-lab) runs on a free Hugging Face
ZeroGPU Space, which sleeps when idle and has a daily GPU quota. It serves the scratch
Transformer, NLLB-200 600M and 1.3B, and Gemma 3 1B live, and shows every system's saved
stress-test outputs. Run it locally with `pip install -e ".[models,demo]"` and
`python app/app.py`; on CPU it serves the scratch Transformer and NLLB-200 600M.

![Demo: every system's output for one stress test, with pass/fail and the reason](docs/demo-stress-tests.png)

## Project structure

```text
src/hindimt/
  cli.py            hindimt command-line interface
  systems/          system registry; NLLB, IndicTrans2, LLM and scratch-model wrappers
  prompts/          versioned LLM prompts (basic, guided)
  checks.py         generic and per-case checks, regex macros for Hindi morphology
  suite.py          load, validate and run the stress suite
  corpus.py         corpus runs and paired comparisons
  metrics.py        BLEU / chrF / chrF++ with bootstrap intervals
  report.py         results/*.json -> results/summary.md, charts, README table
  scratch/          data prep, tokenizer, model, training, decoding, Hub upload
  demo.py           demo logic (model pool, results explorer)
stress_tests/       the 126 test cases, one YAML file per category
results/            per-run JSON results, summary.md, charts, scratch training log
app/app.py          Gradio demo
notebooks/          Kaggle/Colab notebooks for GPU evaluation and training
scripts/            dataset download, Space deployment
tests/              pytest suite (fake tokenizers and models, no downloads)
docs/               screenshots
```

```mermaid
flowchart LR
    Y[stress_tests/*.yaml] --> S[suite: generic + case checks]
    D[IIT Bombay test set] --> C[corpus: BLEU / chrF / chrF++<br/>bootstrap CIs]
    subgraph Systems [system registry]
        N[NLLB-200]
        I[IndicTrans2]
        L[Gemma 3 / Llama 3.2 / Qwen2.5<br/>versioned prompts]
        T[scratch Transformer]
    end
    Systems --> W[cache + timing wrappers]
    W --> S
    W --> C
    S --> R[(results/*.json)]
    C --> R
    R --> P[hindimt report]
    P --> M[summary.md, charts, README]
    R --> G[Gradio demo]
```

**Testing and CI.** `pytest` runs the full suite without downloading any model (fakes stand in
for tokenizers and models), including a train → resume → export → translate cycle of the
scratch Transformer on CPU. GitHub Actions runs `ruff` and `pytest` on Python 3.10 and 3.12.

## Limitations

- **Small suite.** 6–38 cases per category; one case moves a category's pass rate by up to 17
  points, so differences of one or two cases are noise.
- **Pattern-based checks.** A case passes when the expected form is present and the forbidden
  form absent; fluency is not judged, so a clumsy translation with the right word can pass.
- **In-domain advantage on corpus metrics.** The scratch model is trained on the IIT Bombay
  training set and scored on its test set (exact overlaps removed). IndicTrans2's training
  data builds on Samanantar, which includes the IIT Bombay corpus, so it likely shares part of
  this advantage. NLLB's and the LLMs' training data were not checked.
- **Post-hoc adjustments.** After the first NLLB run, the checks were relaxed where they
  rejected six correct translations (spelled-out numbers, alternative phrasings); after the
  first GPU run, the LLM reply parser was fixed. All affected runs were rescored or rerun.
- **The guided prompt is not blind.** It was written with knowledge of the test categories,
  which is the point of the ablation.
- **Sampling ablation:** one model, one seed.
- **IndicTrans2 without a KV cache.** Its remote code requires transformers 4.x and fails
  there with the key-value cache enabled, so it decodes with `use_cache=False`; outputs should
  be unaffected, but throughput is lower.
- **Mixed hardware.** NLLB-200 600M ran on CPU in fp32 and everything else on a T4 in bf16, so
  throughput is comparable only within a device.
- **Tokenisation.** sacreBLEU's 13a tokenizer does not split the Hindi danda (।), which
  slightly affects BLEU but not chrF. Each sentence has one reference.

## Roadmap

- QLoRA fine-tuning of a small LLM on IIT Bombay pairs, to measure how much of the gap to
  dedicated MT models it closes.
- More cases per category, with a second annotator for the expected forms.

## License and acknowledgements

Code is released under the MIT License (see [LICENSE](LICENSE)). The scratch Transformer's
weights are CC BY-NC 4.0, like the data they were trained on; per-sentence corpus outputs are
not committed for the same reason.

- [IIT Bombay English–Hindi corpus](https://huggingface.co/datasets/cfilt/iitb-english-hindi)
  (CFILT, IIT Bombay), CC BY-NC 4.0
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (Meta AI)
- [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) and
  [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit) (AI4Bharat)
- [Qwen2.5](https://huggingface.co/Qwen), [Gemma 3](https://huggingface.co/google) and
  [Llama 3.2](https://huggingface.co/meta-llama), each under its own licence
- [sacreBLEU](https://github.com/mjpost/sacrebleu) for BLEU and chrF

The project started as a course assignment on comparing English→Hindi translation systems and
was rewritten from scratch as an independent learning project.
