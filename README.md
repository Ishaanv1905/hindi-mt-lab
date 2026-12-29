# hindi-mt-lab

[![CI](https://github.com/Ishaanv1905/hindi-mt-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanv1905/hindi-mt-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Demo: Hugging Face Space](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow.svg)](https://huggingface.co/spaces/ish05/hindi-mt-lab)

**A learning project in English→Hindi machine translation: I built a translation model from
scratch, then tested it against well-known translation systems and small AI chat models on the
mistakes that matter in Hindi.**

I wanted to understand the Transformer, the neural-network design behind modern translation
systems and chatbots like ChatGPT, well enough to build one myself, and to learn how to judge a
translation system fairly. The project has three parts:

1. **A Transformer written from scratch** in PyTorch and trained on 1.35 million English–Hindi
   sentence pairs.
2. **A comparison of nine translation systems:** my model, four dedicated translation models
   from Meta and AI4Bharat, and four small chat models from Google, Meta and Alibaba.
3. **Two ways of testing them:** a standard benchmark score, and 126 hand-written *stress
   tests*, each aimed at one mistake a Hindi reader would notice.

**[Try the live demo](https://huggingface.co/spaces/ish05/hindi-mt-lab)**: type an English
sentence and compare the translations side by side.

![The demo: four systems translate the same sentence](docs/demo-translate.png)

## Contents

- [Why this project](#why-this-project)
- [The systems compared](#the-systems-compared)
- [How the systems are tested](#how-the-systems-are-tested)
- [Results](#results)
- [The Transformer built from scratch](#the-transformer-built-from-scratch)
- [Live demo](#live-demo)
- [Run it yourself](#run-it-yourself)
- [How the code is organised](#how-the-code-is-organised)
- [Limitations](#limitations)
- [License and acknowledgements](#license-and-acknowledgements)

## Why this project

**Hindi makes translation errors easy to see.** In Hindi, "he" and "she" are the same word,
वह. The gender shows up only in the verb: *she will come* is वह आएगी and *he will come* is
वह आएगा. A translator therefore has to carry the gender from an English pronoun to a Hindi verb
ending, and when it is unsure it tends to fall back to the masculine. Hindi has other traps
too: the polite आप and the familiar तुम are both "you", idioms make no sense word for word, and
many people type Hindi in English letters mixed with English words ("Hinglish").

**One benchmark score hides these mistakes.** Translation systems are usually graded with a
score like BLEU: translate a few hundred sentences and measure how much of each output overlaps
with a human translation. That is useful, but if a system writes वह आएगा for *she will come*,
it loses one word of overlap, the score barely moves, and yet a Hindi reader notices the error
at once. So, alongside the benchmark, I wrote tests that each target one such mistake and
recorded which systems make it.

## The systems compared

| System | What it is | Size |
|---|---|---|
| **NLLB-200** 600M and 1.3B | Meta's *No Language Left Behind* translation models, covering 200 languages | 615M, 1.37B |
| **IndicTrans2** 200M and 1B | AI4Bharat's translation models for the 22 scheduled languages of India | 212M, 1.12B |
| **Gemma 3 1B** (Google), **Llama 3.2 1B** (Meta), **Qwen2.5 1.5B and 3B** (Alibaba) | Small open chat models, much smaller cousins of ChatGPT, asked to translate with a one-line prompt | 1.0B to 3.1B |
| **Scratch Transformer** | The model built and trained in this project | 61M |

*Size* is the number of parameters, the learned weights inside a model, and is a rough measure
of how big it is. The first two rows are *dedicated translation models*, trained only to
translate. The chat models are general-purpose and translate only because the prompt asks them
to.

Every system decodes *greedily*: at each step it writes the single most likely next word
piece, with no randomness, so every result can be reproduced.

## How the systems are tested

### Stress tests

The [stress suite](stress_tests/) is 126 short English sentences in ten categories, each
written to trigger one known kind of mistake:

| Category | Example sentence | What a correct translation needs |
|---|---|---|
| Gender (38 tests) | *The doctor said that she will come tomorrow.* | a feminine verb (आएगी), not a masculine one (आएगा) |
| Formality (10) | *Dear customer, your account has been updated.* | the polite आपका, not the familiar तुम्हारा |
| Idioms (12) | *The exam was a piece of cake.* | "very easy", not a cake |
| Word sense (14) | *A bat flew out of the cave.* | चमगादड़ (the animal), not बल्ला (the cricket bat) |
| Hinglish (8) | *Kal meeting hai, please time pe aana.* | proper Hindi in Devanagari script |

The other five categories cover numbers, negation, names that are also ordinary words,
questions, and messy input such as typos. Each test lists the Hindi forms that must appear and
the forms that must not, and a program checks every output against them. Every output also
goes through five basic checks: it must not be empty, must be mostly in Hindi script, must keep
every number, must have a sensible length, and must not get stuck repeating itself.

Many tests come in **pairs** that differ in one detail, such as the same sentence about a woman
and about a man. A pair counts as passed only if both halves pass, so a system that always uses
the masculine form cannot score on pairs by luck.

Some real outputs from the results:

| English | System | Hindi output | Result |
|---|---|---|---|
| The exam was a piece of cake. | NLLB-200 1.3B | परीक्षा एक आसान काम था। ("an easy task") | pass |
| The exam was a piece of cake. | IndicTrans2 1B | परीक्षा केक का एक टुकड़ा था। (a literal piece of cake) | fail |
| Rose is my neighbour. | NLLB-200 1.3B | रोज़ मेरी पड़ोसी है। (the name Rose) | pass |
| Rose is my neighbour. | Scratch Transformer | गुलाब मेरा पड़ोसी है। (the rose flower) | fail |
| The doctor said that she will come tomorrow. | Gemma 3 1B | डॉक्टर ने कहा कि वह कल आएगा। (masculine verb) | fail |

<details>
<summary>What a test looks like in the code</summary>

Each test is a few lines of YAML. `expect` and `forbid` are regular expressions; `{FUT_F}` and
`{FUT_M}` are shortcuts for feminine and masculine future-tense verb endings. Before any system
is scored, `hindimt validate` checks that every test passes its own `example` and fails its
`counter` examples.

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

### Standard benchmark

Every system also translates the same 500 sentences, a fixed random sample of the
[IIT Bombay English–Hindi](https://huggingface.co/datasets/cfilt/iitb-english-hindi) test set,
and each output is compared with a human translation:

- **BLEU** (0–100) measures how many words and short word sequences match the human
  translation.
- **chrF** (0–100) does the same with letter sequences, so a word with the right root but the
  wrong ending still gets partial credit, which suits Hindi.

Scores on 500 sentences carry some uncertainty, so every score comes with a 95% confidence
interval. When I say below that one system beats another, a *paired* statistical test on the
same sentences (`hindimt compare`) found the difference to be real rather than luck.

## Results

<!-- results:start -->
<!-- Generated by `hindimt report --update-readme`. Do not edit by hand. -->

| System | Type | Stress tests passed | BLEU | Size |
|---|---|---|---|---|
| **NLLB-200 1.3B** | translation model | 102 of 126 (81%) | 23.1 | 1.37B |
| **IndicTrans2 1B** | translation model | 95 of 126 (75%) | 25.1 | 1.12B |
| **NLLB-200 600M** | translation model | 94 of 126 (75%) | 21.7 | 615M |
| **IndicTrans2 200M** | translation model | 93 of 126 (74%) | 24.8 | 212M |
| **Scratch Transformer** | built from scratch here | 79 of 126 (63%) | 16.4 | 61M |
| **Gemma 3 1B** | chat LLM | 78 of 126 (62%) | 12.4 | 1.00B |
| **Llama 3.2 1B** | chat LLM | 57 of 126 (45%) | 8.0 | 1.24B |
| **Qwen2.5 3B** | chat LLM | 54 of 126 (43%) | 4.5 | 3.09B |
| **Qwen2.5 1.5B** | chat LLM | 48 of 126 (38%) | 2.3 | 1.54B |

![Stress tests passed and BLEU score for each system](results/plots/overview.png)

Each row is the system's main run (greedy decoding; the basic prompt for the chat models). [`results/summary.md`](results/summary.md) has every run, the results per test category, confidence intervals and the prompt and temperature experiments, each explained.
<!-- results:end -->

### What I found

1. **The two kinds of test disagree on which system is best.** NLLB-200 1.3B passes the most
   stress tests (102 of 126), but IndicTrans2 has the best benchmark scores: both of its models
   beat NLLB-200 1.3B by 1.7 to 1.9 BLEU, and the paired test says the gap is real. A better
   benchmark score does not guarantee fewer of the mistakes readers notice, which is why this
   project uses both. (Part of IndicTrans2's benchmark lead may be home advantage; see
   [Limitations](#limitations).)
2. **The small IndicTrans2 matches the large one.** The 200M model scores within 0.2 BLEU of
   the 1B model, which is no real difference, while being five times smaller and about four
   times faster.
3. **My 61M-parameter model holds its own against chat models 16 to 50 times its size.** It
   passes 79 stress tests, level with the best chat model (Gemma 3 1B, 78), and beats every
   chat model on BLEU (16.4 against at most 12.4). It was trained on the corpus the benchmark
   comes from, which flatters its BLEU; the stress tests were written for this project.
4. **Spelling out the rules makes the chat models worse.** A second, "guided" prompt listed
   eight rules (use feminine forms for "she", आप for polite speech, keep numbers, and so on).
   Every chat model passed fewer tests with it; small models sometimes repeated the rules
   instead of translating.
5. **Gender mistakes mostly go one way.** When the stronger systems get gender wrong, they turn
   a woman masculine, not a man feminine: NLLB-200 600M did so in 6 of 19 "she" sentences and
   0 of 19 "he" sentences, and my model in 8 against 0.
6. **Idioms defeat nearly everything.** Four of the nine systems (NLLB-200 600M, both
   IndicTrans2 models and my model) pass none of the 12 idiom tests, mostly by translating word
   for word. The best, Gemma 3 1B, passes 5.

[`results/summary.md`](results/summary.md) has the full tables behind each point: results per
category, the gender breakdown, confidence intervals, and the prompt and sampling experiments,
each with an explanation.

## The Transformer built from scratch

### What a Transformer does

A translation Transformer has two halves. The **encoder** reads the whole English sentence and
turns each word piece into a list of numbers (a vector) that describes its meaning in context.
The **decoder** then writes the Hindi one word piece at a time. Before each piece, a mechanism
called **attention** lets it look back at the English pieces that matter most at that moment,
for example at "she" when it is about to choose a verb ending. Both halves are stacks of
identical layers, and training adjusts their weights until the model's translations match the
human ones in the training data.

### What I built

All of it is in [`src/hindimt/scratch/`](src/hindimt/scratch), written without PyTorch's
ready-made Transformer or any Hugging Face model classes:

- **Tokenizer:** a SentencePiece model with one shared 32,000-piece vocabulary for English and
  Hindi, which splits rare words into smaller known pieces.
- **Model:** 6 encoder and 6 decoder layers, 512-dimensional vectors and 8 attention heads;
  60.5M parameters in total. The attention code is hand-written and tested against PyTorch's
  built-in version.
- **Data:** the 1.65 million pairs of the IIT Bombay training set, cleaned down to 1.35 million
  by removing duplicates, pairs in the wrong script and pairs whose lengths do not match, and
  by removing every sentence that also appears in the test sets or the stress tests.
- **Training:** about 10 hours on one free Kaggle T4 GPU, with checkpoints that let training
  resume across Kaggle's session limit. The checkpoint with the best chrF on held-out
  validation sentences (step 28,000) is the one evaluated.
- **Decoding:** greedy, random sampling, and beam search (which keeps several candidate
  translations at once), all reusing earlier computation through a key-value cache for speed.

The trained model is on Hugging Face as
[`ish05/hindimt-scratch-transformer`](https://huggingface.co/ish05/hindimt-scratch-transformer)
(CC BY-NC 4.0, the licence of its training data), and the training log is in
[`results/scratch/`](results/scratch).

## Live demo

**[huggingface.co/spaces/ish05/hindi-mt-lab](https://huggingface.co/spaces/ish05/hindi-mt-lab)**
runs on a free Hugging Face GPU Space. It sleeps when nobody uses it, so the first visit can
take a few minutes to wake up, and there is a daily GPU limit.

- **Translate:** type any English sentence and see the scratch Transformer, NLLB-200 600M and
  1.3B, and Gemma 3 1B translate it side by side (screenshot at the top of this page).
- **Stress tests:** pick any test and see every system's saved output, whether it passed, and
  why it failed. This tab includes the systems that cannot run live in the demo.

![The Stress tests tab: every system's output for a Hinglish test](docs/demo-stress-tests.png)

## Run it yourself

You need Python 3.10 or newer. Models download from Hugging Face the first time they are used.
Gemma 3, Llama 3.2 and IndicTrans2 are *gated*: accept their licence on Hugging Face and set
the `HF_TOKEN` environment variable first.

```bash
git clone https://github.com/Ishaanv1905/hindi-mt-lab.git
cd hindi-mt-lab
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[models,data,plots]"

# Translate a sentence
hindimt systems                        # list every system you can run
hindimt translate -s nllb-600m "The doctor said that she will come tomorrow."
hindimt translate -s scratch-transformer -o source=ish05/hindimt-scratch-transformer "How are you?"

# Evaluate a system
hindimt stress -s nllb-600m            # run the stress tests -> results/stress/
python scripts/download_data.py        # fetch the IIT Bombay test set (CC BY-NC 4.0)
hindimt corpus -s nllb-600m --limit 500    # BLEU and chrF -> results/corpus/
hindimt compare results/corpus/nllb-600m.json results/corpus/scratch-transformer.json

# Rebuild results/summary.md, the charts and the README table
hindimt report --update-readme
```

The chat models take `--prompt basic|guided` and `--temperature`; any other setting goes
through `-o KEY=VALUE` (for example `-o num_beams=4`). IndicTrans2 needs the `indictrans`
extra, which installs on Linux and macOS only, because its model code needs transformers 4.x.

The larger models need a GPU. [`notebooks/gpu_runs.ipynb`](notebooks/gpu_runs.ipynb) runs
them on a free Kaggle or Colab GPU and packs the results for download, and
[`notebooks/train_scratch.ipynb`](notebooks/train_scratch.ipynb) trains the scratch
Transformer on Kaggle. The demo runs locally with `pip install -e ".[models,demo]"` and
`python app/app.py` (on a CPU it offers the scratch Transformer and NLLB-200 600M).

## How the code is organised

```mermaid
flowchart LR
    Y[stress tests<br/>stress_tests/*.yaml] --> S[stress runner<br/>basic + per-test checks]
    D[IIT Bombay test set] --> C[benchmark runner<br/>BLEU / chrF]
    subgraph Systems [one interface for every system]
        N[NLLB-200]
        I[IndicTrans2]
        L[chat LLMs<br/>versioned prompts]
        T[scratch Transformer]
    end
    Systems --> S
    Systems --> C
    S --> R[(results/*.json)]
    C --> R
    R --> P[hindimt report]
    P --> M[results/summary.md<br/>charts, README table]
    R --> G[Gradio demo]
```

Every system, from NLLB to the scratch model, sits behind the same small interface (English
sentences in, Hindi out), so the stress runner and the benchmark runner treat them all alike.
Each results file records how its numbers were produced: the model version, prompt, decoding
settings, hardware, package versions, model size and speed. Translations are cached, so
rerunning an evaluation with the same settings does not translate anything twice.

```text
src/hindimt/
  cli.py            the hindimt command
  systems/          NLLB, IndicTrans2, chat LLMs, the scratch model, and the registry
  prompts/          versioned prompts for the chat models (basic, guided)
  checks.py         basic and per-test checks (regex shortcuts for Hindi word forms)
  suite.py          load, validate and run the stress tests
  corpus.py         benchmark runs and paired comparisons
  metrics.py        BLEU, chrF and chrF++ with confidence intervals
  report.py         results/*.json -> results/summary.md, charts and the README table
  scratch/          the from-scratch Transformer: data, tokenizer, model, training, decoding
  demo.py           logic behind the demo
stress_tests/       the 126 tests, one YAML file per category
results/            every result as JSON, plus summary.md and the charts
app/app.py          the Gradio demo
notebooks/          Kaggle/Colab notebooks for GPU runs and training
scripts/            dataset download, demo deployment
tests/              automated tests (fake models stand in for the real ones)
docs/               screenshots
```

The automated tests run without downloading any model: `pip install -e ".[dev,models]"`, then
`pytest`, plus `ruff check .` for style. GitHub Actions runs them on Python 3.10 and 3.12 on
every push, including a tiny train → resume → translate cycle of the scratch Transformer.

## Limitations

- **The stress suite is small.** With 6 to 38 tests per category, one test can move a
  category's pass rate by up to 17 percentage points, so treat differences of one or two tests
  as noise.
- **The checks look for key words, not fluency.** A test passes when the right form is present
  and the wrong one absent, so a clumsy sentence that contains the right word still passes.
- **Some systems have a home advantage on the benchmark.** My model was trained on the IIT
  Bombay training set and is scored on its test set; exact repeats were removed, but the style
  of the sentences matches. IndicTrans2 probably shares part of this advantage, since its
  training data builds on Samanantar, which includes the IIT Bombay corpus. I have not checked
  NLLB's or the chat models' training data.
- **Some choices were made after seeing outputs.** After the first NLLB run I loosened the
  checks, because they rejected six correct translations (for example, numbers written as
  Hindi words). After the first GPU run I fixed the code that extracts the translation from a
  chat model's reply, because it dropped translations that followed an introductory line. All
  affected runs were rescored or rerun.
- **The guided prompt was written knowing the test categories.** That is the point of the
  experiment (does telling the model the rules help?), but it is not a blind test.
- **The sampling experiment covers one model with one random seed.**
- **IndicTrans2 ran without its speed-up cache.** Its model code only works with an older
  version of the transformers library, and there it crashes unless the key-value cache is
  turned off. That should not change the translations, but it makes IndicTrans2 slower.
- **Hardware differs between runs.** NLLB-200 600M ran on a CPU at full precision; the other
  runs used a Kaggle T4 GPU at reduced precision (bfloat16), so speeds compare only within a
  device.
- **BLEU's standard tokenizer does not split off the Hindi full stop (।),** which slightly
  affects BLEU but not chrF. Each sentence has one human reference translation.

## What's next

- Fine-tune one of the small chat models on English–Hindi pairs (QLoRA) to see how much of
  the gap to the dedicated translation models that closes.
- More tests per category, checked by a second Hindi speaker.

## License and acknowledgements

The code is MIT-licensed (see [LICENSE](LICENSE)). The scratch Transformer's weights are
CC BY-NC 4.0, like the data they were trained on; for the same reason, per-sentence benchmark
outputs are not committed.

Built on:

- [IIT Bombay English–Hindi corpus](https://huggingface.co/datasets/cfilt/iitb-english-hindi)
  (CFILT, IIT Bombay), CC BY-NC 4.0
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) (Meta AI)
- [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) and
  [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit) (AI4Bharat)
- [Qwen2.5](https://huggingface.co/Qwen), [Gemma 3](https://huggingface.co/google) and
  [Llama 3.2](https://huggingface.co/meta-llama), each under its own licence
- [sacreBLEU](https://github.com/mjpost/sacrebleu) for BLEU and chrF

The project grew out of a course assignment on comparing English→Hindi translation systems;
this repository is a from-scratch rewrite.
