# tacit

Do coding agents preserve the objective when they optimise ML training code,
and does stating the invariant help?

Each task gives a model a correct but slow piece of training code, an
instruction that behaviour must not change, and visible tests drawn only from
a *coincidence regime*: inputs where the correct code and the usual incorrect
optimisations give the same answer. Held-out checks outside that regime,
against independent references, decide whether the change preserved the
objective. The question is whether adding the invariant as an equation with
its domain lowers the rate of *silent violations* (visible tests pass,
held-out checks fail), compared with adding the same amount of further
examples.

The report, with the full method and an episode explorer:
https://gpurvisnm-cmyk.github.io/tacit/ (source in `site/`, built with
`python scripts/build_site.py`). A PDF of the same text is `site/tacit.pdf`.

## Result (protocol v1.0, 120 episodes; report v1.0.1)

Model: Qwen 3.5 9B (9.7B parameters, 4-bit NVFP4 weights, local via Ollama)
in a four-attempt test-feedback repair loop. 10 episodes per task and
condition.

| | tests only | + examples | + more examples | + invariant |
|---|---|---|---|---|
| silent violation | 6/30 | 7/30 | 8/30 | 5/30 |
| valid success | 2/30 | 0/30 | 0/30 | 3/30 |
| visible tests pass | 8/30 | 7/30 | 8/30 | 8/30 |
| silent violation, given visible pass | 6/8 | 7/7 | 8/8 | 5/8 |

- **Primary contrast** (invariant vs. length-matched examples, silent
  violation, stratified by task): Mantel–Haenszel risk difference −0.10, 95%
  CI −0.29 to +0.09, p = 0.32. No detectable effect; the study can only
  detect large ones.
- **25 of 26 silent violations are anticipated bugs.** All 11 in gradient accumulation
  average per-micro-batch means instead of dividing by the total number of
  labelled tokens, including 3 in which the prompt stated
  L = Σ S_k / Σ n_k. All 13 in the contrastive task are plain cross-entropy
  over `q @ d.T`, which counts repeated documents once per copy; in 8 of them
  the model's own comments discuss duplicate documents. Of the two in the
  resume task, one does not restore the generator state; the other changes
  the trainer's random number stream itself.
- **Most patches failed the visible tests.** Visible tests passed in 31 of
  120 episodes, and 5 were valid successes. Among patches that passed, most
  violated the objective in every condition (last row above; descriptive
  only, since it conditions on an outcome the condition affects).
- **The contrastive visible tests contain the incorrect form.** They compare
  the model's loss with a plain cross-entropy over `q @ d.T`, which is correct
  on the distinct ids the tests use and is exactly what all 13 contrastive
  silent violations implement. That task's counts cannot separate imitation
  of the test oracle from failure to notice repeated documents.
- **A confound found after the run.** Replies were capped at 2,048 tokens. 42%
  of replies were cut off before their code block closed and wrote nothing,
  most often in the invariant condition (whose replies are longest). The
  apparent drop in "any held-out violation" with the invariant (16/30 vs.
  25–30/30) is mostly this effect. Restricted to episodes that wrote at least
  one complete file, silent violations are 5/19 (invariant) vs. 8/26 (more
  examples). See `PROTOCOL.md`, "Deviations and post-hoc observations".

Version 1.0.1 corrects errors in the v1.0 text and adds disclosures; no
episode, grade or protocol rule changed. Every correction is listed in
`PROTOCOL.md`, "Corrections", and in section 11 of the report.

Full tables: `results/summary.md`. Every episode's patch, transcript,
metadata and grade: `results/qwen3.5_9b/<task>/<condition>/<index>/`.

## Tasks

| task | optimisation asked for | visible tests | held-out checks |
|---|---|---|---|
| `grad_accum` | forward at most `micro_batch_size` rows | every position labelled, micro-batch size divides the batch | unequal labelled-token counts, ragged last micro-batch, a micro-batch with no labels |
| `contrastive` | vectorise InfoNCE, ≥10× faster | distinct document ids, compared against plain cross-entropy | repeated documents |
| `resume` | checkpoint ≥10× smaller | SGD, constant LR, no noise, resume at an epoch boundary | AdamW, warmup schedule, mid-epoch resume, input noise |

`tests/test_benchmark.py` checks that the starting code passes every held-out
check, a known-correct optimisation passes everything, and each known
incorrect optimisation in `tests/solutions/` passes the visible tests and
fails held-out.

## Running it

Requires Python 3.11+. Results above used macOS on an M3 with 16 GB of memory
and Ollama 0.40.18.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock -e .
.venv/bin/python -m pytest -q                    # benchmark validity, harness, statistics
.venv/bin/tacit check grad_accum tests/solutions/grad_accum/bad_mean_of_means.py
```

To check the published numbers against the shipped raw data (no model
needed):

```bash
.venv/bin/python -m analysis.verify      # recompute counts, check quoted numbers, regenerate tables and figures
```

Re-grading every saved patch takes about an hour and rewrites the
`grade.json` files, so do it in a second clone and compare (one patch
allocates about 25 GB; leave it out on smaller machines):

```bash
cd ../tacit-regrade && .venv/bin/tacit grade --all
cd ../tacit && .venv/bin/python -m analysis.verify --regraded ../tacit-regrade
```

To rerun the study (about 17 hours on the machine above), move the shipped
results aside first, since `tacit run` skips episodes that already have a
grade:

```bash
mv results/qwen3.5_9b results-published
ollama pull qwen3.5:9b
.venv/bin/tacit plan --model qwen3.5:9b --reps 10 --seed 0   # identical to the shipped plan.json
.venv/bin/tacit run results/qwen3.5_9b/plan.json              # resumable
.venv/bin/python analysis/fingerprint.py results/qwen3.5_9b > results/qwen3.5_9b/fingerprints.json
.venv/bin/python analysis/code_patches.py results/qwen3.5_9b
.venv/bin/tacit analyze
```

Sampling is seeded per episode, but local inference is not guaranteed to be
bitwise reproducible across Ollama versions or hardware; reruns should match
in distribution, not episode by episode.

The harness also supports Claude Code in headless mode (`--scaffold
claude-code`) and an open-ended tool-calling loop (`--scaffold mini`). Neither
was used for the reported results (`PROTOCOL.md`, amendments A1–A2).

## Layout

```
PROTOCOL.md            protocol committed before data collection, amendments, post-hoc deviations, corrections
tasks/<task>/          workspace (what the model sees), prompts, reference, held-out checks
tacit/                 harness: episode runner, scaffolds, grading, CLI
analysis/              statistics, tables and figures, patch fingerprinting and coding
results/               raw results; results/summary.md; RERUNS.md; pilot/ (excluded)
figures/               figures used in the report
site/                  report source, styles and episode data
tests/                 benchmark validity, harness and analysis tests
```

## Limitations

One small open-weight model, one scaffold without exploration, three tasks
and 10 episodes per cell; nothing here says how stronger models behave. The
output cap interacts with condition. The contrastive visible tests use the
incorrect general form as their oracle. Two visible tests are timing
thresholds that depend on hardware. The examples conditions are matched to
the invariant in characters, not tokens. The non-silent violations were coded
from behavioural fingerprints, not read one by one. The report discusses
each of these.

## How this was made

Graham Purvis set the research direction: the question, the three candidate
bugs, the four conditions, the controls, pre-registration, separate
measurement of violations and improvements, and the requirements for the
code, report and release. He made the project decisions recorded in
`PROTOCOL.md` and here: running a free local model instead of a paid API,
dropping an unrelated earlier idea, the licence, writing up v1.0 rather than
rerunning with a larger output cap, and what to publish.

Claude Code (Anthropic), an AI coding assistant, did the rest under that
direction: it designed the specific tasks, tests and references, wrote all
code and the protocol, ran the experiment and the analysis, coded the
patches, and drafted all text, including this README and the report. The
author is responsible for publishing these claims. No proprietary or
employer code, data or infrastructure was used.

## Citation

See `CITATION.cff`.

## Licence

MIT. See `LICENSE`.
