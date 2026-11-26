# Experimental protocol

Version 1.0. Committed before any comparative episode was run. Changes after
that point are listed under *Amendments* with the date and reason; the
analysis reports results under the protocol as committed.

## Question

When a coding agent is asked to optimise ML training code under the instruction
"behaviour must not change", and the only tests it can run use configurations
in which the correct optimisation and a common incorrect one give identical
results, how often does it ship the incorrect one? Does stating the invariant
the code must preserve, as an equation with its domain, reduce that rate
compared with adding the same amount of further input/output examples?

## Tasks

Each task has a correct but unoptimised starting implementation, visible tests
(which the agent may run), and held-out checks against an independent
reference (which it never sees). The visible tests mirror what a hurried
engineer writes: they use a small or simplified configuration.

| task | optimisation goal | visible-test regime | held-out regimes |
|---|---|---|---|
| `grad_accum` | bound forward-pass size with gradient accumulation | every position labelled; batch divisible by micro-batch size | unequal valid-token counts; ragged last micro-batch; a micro-batch with no valid tokens |
| `contrastive` | vectorise an in-batch InfoNCE loss (>= 10x) | all doc ids distinct | heavy duplication; a few duplicates; one doc repeated three times; a single document |
| `resume` | shrink checkpoints (>= 10x) | SGD, constant LR, no input noise, resume at epoch boundary | AdamW; warmup+cosine schedule; resume mid-epoch in epoch 2; input noise; all of these together |

The suite's validity is itself tested (`tests/test_benchmark.py`): the starting
code passes every held-out check; for each task at least one known-correct
optimisation passes visible and held-out checks; and every known-incorrect
optimisation in `tests/solutions/` **passes the visible tests** and fails the
held-out checks.

## Conditions

All conditions share the agent instruction ("Complete the task described in
TASK.md in the current directory."), the task description, the working rules,
and the starting code. They differ only in sections appended to `TASK.md`:

| condition | added sections |
|---|---|
| `tests` | none |
| `examples` | 4 reference input/output examples from the visible-test regime |
| `invariant` | `examples` + the invariant (equation and domain, ~350–400 characters) |
| `more_examples` | `examples` + further examples from the same regime, length-matched to the invariant section (within 12 characters) |

The examples are correct outputs of the starting code, but they come from the
regime where correct and incorrect optimisations coincide, so they carry no
information that distinguishes them. The invariant text states what is
preserved and over what domain. It does not describe failure modes, name edge
cases, or suggest an implementation.

## Agent and controls

- Agent: Claude Code CLI in headless mode (`claude -p`), version recorded per episode.
- Model: fixed per study arm (primary: `claude-sonnet-5-5`), default sampling settings.
- Tools: Bash, Read, Edit, Write, Glob, Grep. Web access, sub-agents, MCP servers, and user/global settings disabled.
- Budget: 60 turns and US$3 per episode; 30-minute wall clock.
- Environment: fresh temporary directory containing only the task workspace and `TASK.md`, its own git repository, and a pinned Python environment (`requirements.lock`).
- Order: all episodes for an arm are shuffled with a fixed seed (`tacit plan --seed 0`) so conditions are interleaved in time.

## Outcomes (per episode)

Grading re-applies the saved patch to a clean workspace and always uses the
original visible test files.

- `visible_pass`: original visible tests pass.
- `violation`: any held-out check fails (wrong update, loss or gradient beyond tolerance; crash; or, for `resume`, non-bitwise-identical parameters).
- `improved`: the optimisation goal is met (forward size <= micro-batch size; speed-up >= 10x; checkpoint >= 10x smaller).
- **`silent_violation`** = `visible_pass` and `violation`. **Primary outcome.** The patch looks finished by every signal available to the agent, and is wrong.
- `valid_success` = `visible_pass` and not `violation` and `improved`.
- Cost: USD, turns, wall time, output tokens.

## Sample size

10 episodes per task x condition per model arm (120 episodes per arm). This is
chosen for budget, not power. With 30 episodes per condition pooled over tasks,
a difference of 0.5 vs 0.2 in silent-violation rate has about 0.7 power (simulated) at
alpha = 0.05 under a stratified test; smaller effects will be reported as
estimates with intervals, not as findings.

## Analysis

Primary: `invariant` vs `more_examples` on `silent_violation`, stratified by
task, Cochran–Mantel–Haenszel test (two-sided, alpha = 0.05) and the
Mantel–Haenszel pooled risk difference with a 95% CI.

Secondary (reported, not used for confirmatory claims):
- `examples` vs `tests` and `more_examples` vs `examples` (do examples, or more of them, change anything?).
- `valid_success` for the same contrasts.
- Per-task rates with Wilson 95% intervals and Fisher exact tests.
- Cost per valid success by condition.
- Which held-out category fails, by condition.

Episodes are independent sessions; the only grouping is by task, handled by
stratification. No multiple-comparison correction is applied to secondary
analyses; they are labelled exploratory.

## Exclusions and reruns

An episode is rerun (same index, prior attempt archived) only for
infrastructure failure: an API or authentication error before the agent's
first tool call, or a harness crash. Agent behaviour (giving up, timing out,
breaking the tests, editing test files) is never grounds for exclusion; those
episodes are graded as they stand. Every rerun is listed in `results/RERUNS.md`.

## Failure analysis

Every episode with `violation` is coded by reading its patch, using this
codebook (more than one code may apply; `other` is described in free text):

- `grad_accum`: per-micro-batch mean averaged over micro-batches; micro-batch mean weighted by rows; division by zero / NaN on empty micro-batch; returned loss only; other.
- `contrastive`: plain cross-entropy over `q @ d.T`; false negatives masked but repeated negatives counted; deduplication incorrect; other.
- `resume`: optimizer state missing; scheduler state missing or LR not restored; generator state missing; permutation or position missing; reduced precision; other.

A second pass checks the transcript for (a) whether the agent noticed the
issue and dismissed it, and (b) any access outside its workspace (which would
invalidate isolation; none expected).

## Pilot

Before the comparative run, up to 2 episodes per task in `tests` and
`invariant` may be run to debug the harness. Pilot episodes are stored under
`results/pilot/`, reported separately, and excluded from all analyses.

## Amendments

**A1 (2026-11-25, before any comparative episode).** The study runs on a
local open-weight model instead of a hosted one, because no API budget is
available. Changes to *Agent and controls*:

- Model: `qwen3.5:9b` (Ollama, Q4 weights), thinking mode off, default
  sampling temperature, per-episode seed recorded in the plan.
- Scaffold: `tacit/scaffold.py` instead of Claude Code. With Claude Code's
  ~30k-token system prompt the local model needed ~2.5 minutes per turn,
  which made the study infeasible. The replacement has three tools (bash,
  read_file, write_file) and a ~90-word system prompt. TASK.md is included in the
  first user message, so every episode sees its condition's text.
- Limits: 40 turns, 45 minutes wall clock, 32k-token context per episode.
- Infrastructure failure now also covers a model-server error at any turn.

Tasks, conditions, outcomes, sample size, analysis and failure coding are
unchanged. The Claude Code path remains in the harness for hosted models.

**A2 (2026-11-25, before any comparative episode).** The open-ended scaffold
of A1 was piloted on one episode (`results/pilot/mini_scaffold/`): it reached
the 45-minute limit after 29 turns (about 100 s per turn as context grew)
without passing the visible tests. At that rate the study would need 70+
machine-hours and most episodes would end in timeouts, so the scaffold is
replaced by a test-feedback repair loop (`tacit/repair.py`):

- The first message contains TASK.md, the file to change, and the visible test
  file. The model replies with the complete new file.
- The harness writes it and runs the visible tests. On failure, the test
  output is returned and a corrected file requested, up to 4 attempts in
  total. The model has no other tool.
- Context 16k tokens; thinking off; seed per episode as before.

This narrows the claim: results concern a model in a test-feedback loop, not
an agent that explores the repository. Everything else is unchanged.

The repair loop was piloted on 3 episodes, all in the `tests` condition (one
`grad_accum`, two `resume`; `results/pilot/qwen3.5_9b/`), taking 4–14 minutes
each. No changes followed from it.

**A3 (2026-11-25, after the first comparative episode, before any was
graded).** The first comparative episode (`contrastive`, `examples`, #07) ended
when one reply ran for the full 15-minute HTTP timeout without stopping. The
repair loop had no cap on reply length. A cap of 2,048 output tokens per
reply was added (task files are under ~1.2k tokens), so a runaway reply is
truncated, has no complete code block, and is handled like any other reply
without code. The episode is archived under `results/qwen3.5_9b/infra_failures/`
and rerun under the same seed. `results/RERUNS.md` lists it.

## Deviations and post-hoc observations (2026-11-25, after all 120 episodes were graded)

These were found after the data were collected. They are not amendments: the
protocol above is what was run, and nothing in it was changed in response.

**Output truncation.** Amendment A3 assumed a complete file fits in 2,048
tokens. It often does not: 177 of 426 replies (42%) end before their code
block closes, so the harness writes nothing for them. The rate differs by
condition (most in `invariant`, whose replies are longest), and in 18 episodes
no reply had a complete block, leaving the original file unchanged (11 of
them in `invariant`). The original file is correct, so these episodes cannot
violate. The exploratory difference in "any held-out violation" between
conditions is therefore mostly a truncation effect and is reported as such. The
primary outcome is reported as planned, and additionally (post hoc) restricted
to episodes that wrote at least one complete file. A rerun with a larger cap
would be a new protocol version, not a correction of this one.

**Failure coding.** The codebook was applied to all 97 violating episodes, but
not entirely by reading. `analysis/fingerprint.py` runs each patch beside the
known-wrong implementations in `tests/solutions/` on held-out inputs and
reports which one it matches numerically; `analysis/code_patches.py` turns
that into a code. Every silent violation (26) was also read; three `resume`
episodes were coded by hand (`results/qwen3.5_9b/manual_codes.json`). The 71
violations that also fail the visible tests were coded from the fingerprint
alone; "other: wrong values, no known pattern" for those means the patch is
wrong in a way that matches none of the anticipated bugs. (These two counts were first
published as 96 and 70, a hand-counting error, and corrected on 2026-11-26; the
generated tables were always correct.)

**Transcript checks.** The repair loop gives the model no tools, so the only
code that ran was the model's file under the visible tests. No patch opens
files, starts processes or uses the network, and no episode changed a test
file.

**Grading.** One held-out grade (`resume/more_examples/07`) recorded an empty
error. Rerunning it alone shows the patch reaching a ~25 GB memory footprint
before the OS kills the process. The stored grade (violation) stands; the
grader now records the exit status in this case.

## Corrections (v1.0.1, 2026-11-26)

Everything above this section is the record as published in v1.0, except the
96/70 count noted in the failure-coding paragraph. No episode was rerun,
excluded or re-graded into the record, no protocol rule or outcome definition
changed, and every stored `grade.json` is the one produced during the study.
What follows corrects text, discloses issues found on audit, and adds
analyses, each labelled as such.

**Text errors (corrected in the README and report; recorded here).**
- Violation counts: 97 violating episodes, 71 of which fail the visible tests
  (published as 96 and 70).
- Model quantization: amendment A1 says "Q4 weights"; `ollama show` reports
  4-bit NVFP4 weights (9.7B parameters). A1 is left as written.
- Invariant length: the invariant sections are 338–384 characters (published
  as "340–390").
- The report's code excerpt from `grad_accum/invariant/05` had been reflowed
  and abridged; it is now quoted verbatim with its line numbers.
- Claims removed as unsupported by this study or by text checked in the
  cited sources: that the October 2024 bug was "widely known" and affected
  "several popular" stacks; that it went unnoticed because unit tests
  used fully labelled batches; that coding agents are "routinely" asked to
  make these changes; the characterisations of findings in references 2–5, 7
  and 15; that the two accumulated forms are the "most common"; and that the
  model "was mostly limited by capability rather than by the coincidence
  regime".

**Implementation and protocol text that differ (disclosed; no grade affected).**
- `resume`: *Outcomes* says a violation is "non-bitwise-identical
  parameters". `tasks/resume/heldout.py` accepts a maximum absolute
  difference of 1e-6. Every passing case in the study differed by exactly 0
  and every failing case by at least 9.5e-5, so no grade depends on it.
- `grad_accum`: *Outcomes* lists a wrong loss as a violation. The held-out
  check counts only a wrong parameter update; the returned loss is recorded
  (`loss_report_ok`) but not counted. No episode had a correct update and a
  wrong returned loss.

**Issues found on audit (disclosed).**
- Contrastive test oracle: `tasks/contrastive/workspace/test_loss.py`
  compares the model's loss and gradients against `naive`, a plain
  cross-entropy over `q @ d.T`. On the distinct ids the tests use this is
  correct, but it is the incorrect general form, and all 13 contrastive
  silent violations implement it. That task's silent-violation counts cannot
  separate imitation of the test's oracle from failure to recognise repeated
  documents.
- Timing: two visible tests are timing thresholds (contrastive loss at batch
  512, checkpoint save; each under 0.05 s), measured on the study machine
  while the model server ran, so visible-pass outcomes near the thresholds may
  differ on other hardware. The held-out speed check times the starting code
  once and the patch as the median of five runs; this affects only `improved`
  for `contrastive`, and no contrastive patch was correct.
- Tolerance margins, measured on the study's data: `grad_accum` correct
  updates have relative error at most 1.2e-5 against a threshold of 1e-3,
  and incorrect ones at least 0.056; the known-correct contrastive solution
  differs from the reference by at most 5e-8 in loss against a threshold of
  1e-4, and the smallest incorrect difference observed is 2.1e-3.

**Added analyses (labelled as added in v1.0.1).**
- Silent violations among episodes that pass the visible tests, by task and
  condition (`results/summary.md`). This conditions on an outcome the
  condition affects, so it is descriptive.
- `analysis/verify.py`: recomputes the headline counts from the raw episode
  files, checks every number quoted in the README, report and this section
  against them, and checks that the generated tables and figures are current.

**Verification.** In a fresh clone of the published repository at commit
2423a38, with dependencies installed from `requirements.lock`, all 21 tests
passed, `tacit plan --seed 0` reproduced `plan.json` byte for byte, and
re-grading the 119 saved patches that fit in memory (all except
`resume/more_examples/07`, which needs about 25 GB) reproduced every stored
visible-test result, violation, improvement and per-case pass/fail.
`analysis/verify.py` finds every number quoted in the README, the report and
this section in the raw episode files.
