# COOKBOOK-EV-001 — every cheap way to improve a local model, proven on the real `apr`

- Status: PROPOSED v0.3 · 2026-12-24 · owner: Noah Gift
- Ruled 2026-12-24 `[O]`: a dedicated agy cop owns this spec and both of its lanes. This spec calls it "the cop" (§6, Appendix E). v0.3 repairs ordering gaps and source facts, adds AF-09, Qwen4-35B-A3B as a second bench model, the I-12 fixture, T2-13 (held), and the T0-14 opening rule after AF-03.
- Parents: #445 (recipes that run the real apr), #443 (coverage is derived), #442 (receipts are required). Feeds: `HF-DAILY-001`. Related: aprender `BEAT-2X-001`.
- Drop at `docs/specifications/COOKBOOK-EV-001-hf-model-improvement.md`. Run: `Implement docs/specifications/COOKBOOK-EV-001-hf-model-improvement.md autonomously.`
- Read at: apr-cookbook `f3b97cc` (2026-12-23) and aprender `4be74547` (0.83.0, 2026-12-24).
- Paths: a path that starts `aprender:` is in paiml/aprender at the commit above. Every other path is in this repo.
- Marks: `[V]` read at the source named · `[C]` computed here · `[O]` operator's rule · `[X]` third party, never a claim · `[A]` estimate · `[U]` not measured; the row that measures it is named.

---

## ELI5

**Goal.** A complete list of the cheap ways to make a local model better: smaller, faster, or better at a task. Each one is a recipe. A recipe runs the released `apr` on a real model and leaves a receipt with the number before and the number after.

**The answer.** Two lanes that never wait for each other, under one dedicated cop.

- **Lane C, the cookbook worker.** It builds recipes in order of effort: first what changes no weights, then what changes weights with no training, then short training.
- **Lane A, the aprender fixer.** When a recipe cannot pass because `apr` is missing something or does the wrong thing, the worker commits the failing recipe, writes one finding line, and moves on. The fixer takes the finding. The fix is done when that same recipe passes.

**Why this finds bugs.** The cookbook has 1,829 examples and none of them runs `apr`. They work on made-up tensors inside the cookbook's own code. A real model through the real binary fails in ways a made-up tensor cannot.

**What I found by reading, before any recipe ran.**

- Of 52 techniques, `apr` can do 23 today. 18 are part-built or not wired up. 11 are not in the stack.
- `apr prune --method wanda` runs plain magnitude pruning. So do `sparsegpt`, `structured` and `width`.
- `apr merge` loads every model into memory as 32-bit floats. Two 4B models, a base and the result hold 67 GB `[C]`.
- 88 of 198 command lines in the cookbook's example headers name a verb or flag `apr` does not have.

**First step.** Four rows that build nothing new: run the list on the release binary, fix the header lines, build the judge, pin the test bench.

**What stops the line.** A recipe that passes on a fallback path · a number that is not finite · a gain claimed on the data it was tuned on · a workaround written in the cookbook for a bug in `apr`.

**Done when.** Every technique in §1.3 has a receipt with a verdict, or a finding with an owner.

---

## §0 Operating assumptions

1. **The ask** `[O]` (2026-12-24). List every way to improve a local model, low effort first: merge, quantize, QLoRA and the rest. Check the cookbook covers them. Spec a cookbook worker that builds the examples, files bugs, and has aprender fixed in parallel.
2. **Words.** A *technique* is one row of §1.3. A *recipe* is a file of `apr` commands with a claim. A *receipt* is what a run of that recipe on a fleet host wrote. An *in-process example* is one of the 1,829 `cargo run --example` programs. *Covered* means a release receipt with any verdict except NOT-RUN. *Proven* means the verdict IMPROVES.
3. **Effort tiers** `[A]`. **T0**: no weights change. **T1**: weights change, no gradients, at most 15 minutes. **T2**: training, at most 60 GPU-minutes on one card. **T3**: more. T3 is listed and held.
4. **EV.** Gain per minute. Gain is the low end of the measured ratio minus one. Minutes are wall time of the recipe's change step. Techniques are ranked inside one axis (smaller, faster, better at a task). The axes share no unit, so there is no single ranking.
5. **Nothing was run for this spec.** No `apr` binary was at hand. Every status in §1.3 is read from source at the commit above. EV-00 replaces each with a run.
6. **Guide coverage.** The project guide holds nothing on the cookbook's recipe lanes. This spec is grounded in the two repos, the open tickets and `HF-DAILY-001`.
7. **This spec publishes nothing.** It hands proven recipes to `HF-DAILY-001`, whose gate compares with Unsloth and publishes.
8. **Tools.** The published `apr`. `pv` for shapes. `pmat query` for code search. Provisioning through `forjar apply` or make targets. No Python.
9. **One cop** `[O]` (2026-12-24). A dedicated agy cop owns this spec. It runs both lanes, mints the tickets, and takes orders from the controller only.

---

## §1 Ground truth (frozen 2026-12-24; EV-00 re-derives it)

### 1.1 The cookbook today

| # | Fact | Where |
|---|---|---|
| G1 | 1,829 examples in 37 folders. 0 start the `apr` binary `[C]`. #439 says the same | `Cargo.toml` (`[[example]]` count); scan of `examples/` |
| G2 | The README gives three totals: 341, 496 and 1,829 | `README.md:116`, `:151`, `:163` |
| G3 | 8 recipes run the real `apr`: capability, code, inspect, run (3), tensors, validate. None is on a verb that changes a model | `recipes/apr/` |
| G4 | Receipts exist for 0.69.1 only, 8 each on two GPU hosts. aprender is at 0.83.0. The cookbook builds against 0.82.0 from crates.io; `CLAUDE.md` still says 0.31.2 by path | `receipts/`; `Cargo.toml:80`; `CLAUDE.md` |
| G5 | The fine-tune tier has 155 examples. The 27 files of `src/finetune/` call no aprender crate `[C]`. They test the cookbook's own arithmetic | `src/finetune/` |
| G6 | One example's header promises a perplexity bound. Its body asserts a memory ratio computed from constants | `examples/finetune/t2_qlora_4bit_rank16_mistral.rs` |
| G7 | 243 header lines give a "CLI equivalent". 45 use verbs with subcommands and were not checked. Of the other 198: 110 pass, 84 name a flag the verb lacks, 4 name a verb `apr` lacks. 88 wrong, 44.4% (the 45 / 110 / 84 / 4 split is re-derived by EV-01) `[U, EV-01]` | checked against the clap definitions in `aprender:crates/apr-cli/src/` |
| G8 | Example: the header says `apr quantize --method gptq --bits 4 --group-size 128`. `apr quantize` has `--scheme`, `--format`, `--batch`, `--plan`, `--force` | `examples/optimize/quantize_gptq.rs`; `aprender:crates/apr-cli/src/commands_enum.rs` |
| G9 | `make gate` checks the README's shape. It does not judge recipes | `Makefile:34` |
| G10 | The recipe kind has one command and three checks: exit code, text contained, JSON fields. It cannot state a before and an after | `contracts/cookbook-recipe-v1.yaml`; `recipes/README.md` |
| G11 | Four Python scripts remain, the recipe runner among them; their removal and Rust runner replacement need a dedicated ticket under #445 | `scripts/run_recipes.py` |

### 1.2 `apr` today (read, not run)

| # | Fact | Where |
|---|---|---|
| G12 | **Four prune methods are one method.** `structured`, `width`, `wanda` and `sparsegpt` call `prune_magnitude`. `--calibration` is refused. Wanda and SparseGPT code exists and is not called | `aprender:crates/apr-cli/src/commands/prune.rs:326-332`, `:147`; `aprender:crates/aprender-core/src/pruning/` |
| G13 | `apr merge` parses 12 strategies. Its help names 5. The scales, the outlier cut and the layer ranges are fixed in code, and `passthrough` is refused outright | `aprender:crates/aprender-core/src/format/converter/merge.rs`; `aprender:crates/apr-cli/src/commands/merge.rs:295-304` |
| G14 | `apr merge` loads every model whole, as f32. It reads `.apr`, `.safetensors` and `.gguf` | `apr_merge` in `aprender:crates/aprender-core/src/format/converter/ties_merge.rs` |
| G15 | `apr quantize` has four schemes: int8, int4, fp16, q4k. Lint verbs exist for importance matrix, AWQ, GPTQ, FP8 and NF4. NF4 and FP8 quantizer code exists in the stack, only not behind `apr quantize`; no quantizer stands behind importance matrix, AWQ or GPTQ | `aprender:crates/apr-cli/src/commands_enum.rs`; `aprender:contracts/apr-cli-commands-v1.yaml` |
| G16 | `apr finetune --method` takes auto, full, lora, qlora. DoRA and PiSSA have their own files in the trainer crate. rsLoRA and LoRA+ are named there; IA3 is a name only and LoftQ has no code. None can be reached from the flag | `aprender:crates/apr-cli/src/model_ops_commands.rs`; `aprender:crates/aprender-train/src/lora/` |
| G17 | `apr finetune --qlora` trains one made-up layer (BEAT-2X G3). A build without the `training` feature writes an adapter it never trained. Whether the release has that feature is `[U]` | `aprender:crates/apr-cli/src/commands/finetune_qwen4.rs`; `execute_training_stub` in `aprender:crates/apr-cli/src/commands/finetune.rs` |
| G18 | `apr distill` defaults to `--backend fixture`: a teacher and student held in memory, no model file | `aprender:crates/apr-cli/src/model_ops_commands.rs:236-238` |
| G19 | `apr tune` plans. It refuses `--train-data` and `--freeze-base`. Its search covers `--task classify` | `aprender:crates/apr-cli/src/commands/tune.rs:80-85` |
| G20 | Drafter flags exist on `apr cbtop` only. `apr` drafts on Qwen4; the Qwen3.5 loader skips the draft block (BEAT-2X G9) | `aprender:crates/apr-cli/src/extended_commands.rs`; `aprender:crates/aprender-serve/src/speculative.rs` |
| G21 | A training recipe file exists: base, data, method, held-out set and seed in one file. The held-out set is required. Status partial | `aprender:contracts/apr-recipe-v1.yaml`; `apr finetune --recipe` |
| G22 | Preference tuning and group-rollout RL code exists with no verb | `aprender:crates/aprender-core/src/online/dpo.rs`, and `grpo.rs` beside it |

### 1.3 The list: 52 techniques in scope, 5 held

Class, from source: **R** the verb reaches its own code · **C** a chain of working verbs, no new code · **P** partly there · **N** the name is accepted and other code runs · **L** code exists, no verb reaches it · **0** not found · **?** not read. "Ex." is an in-process example by name: Y, lint (a lint example only), or –.

**T0 — no weights change.**

| # | Technique | Shows (gain ← guard) | `apr` today | Class | Ex. |
|---|---|---|---|---|---|
| T0-01 | Chat template, stop tokens, tokenizer | task score ← clean stop rate, tokens per answer | `apr run --chat`, `apr chat` | R | Y |
| T0-02 | Thinking on or off | task score ← tokens per answer | `--thinking`; 2 recipes | R | – |
| T0-03 | Sampling: temperature, top-k, top-p, repeat penalty, seed | task score ← non-repetition rate, tokens per answer | `apr run` flags | R | Y |
| T0-04 | Sampling: min-p, typical-p, DRY | fewer loops ← task score | min-p and DRY exist in `aprender-serve` with no verb; typical-p missing | L | lint |
| T0-05 | Grammar and JSON schema | share of outputs that parse ← task score, speed | `--grammar`, `--json-schema` | R | lint |
| T0-06 | System prompt and few-shot examples | task score ← prompt tokens | `apr chat --system` | R | – |
| T0-07 | Context length | memory ← score on long input | `--context-length` | R | Y |
| T0-08 | Retrieval: index, query, rerank | answers on your own documents ← latency | `apr rag`, `apr embed`, `apr rerank` | R | Y |
| T0-09 | Embedding dimension cut | index size ← recall | `apr embed --dim` | R | lint |
| T0-10 | Vote over n samples | task score ← tokens | chain of `apr run` | C | Y |
| T0-11 | Drafter: draft model, extra head, n-gram | tokens per second ← same text | Qwen4 only; flags on `apr cbtop` (G20) | P | Y |
| T0-12 | KV-cache quantization | memory per slot ← task score | code in `aprender-serve/src/paged_kv`; no flag | L | Y |
| T0-13 | Tool use and agent loop | tasks solved ← turns | `apr code`; 1 recipe | R | Y |
| T0-14 | Control vectors for tone and style | habit moves (e.g., answer length) ← task score, harmful-prompt refusal rate | not found | 0 | – |

**Second bench model for T0-01, T0-02, T0-03 and T0-05.** Qwen4-35B-A3B at 4 bits, on the 128 GB host only. For this model the four are class N today: the option is accepted and dropped. The repair is under aprender #8079, not in lane A. Receipts come with the release that holds it.

**T1 — weights change, no gradients.**

| # | Technique | Shows (gain ← guard) | `apr` today | Class | Ex. |
|---|---|---|---|---|---|
| T1-01 | Quantize: fp16, int8, int4, Q4_K | bytes, tokens per second ← task score | `apr quantize --scheme` | R | Y |
| T1-02 | Mixed precision per tensor | task score at equal bytes | not found | 0 | Y |
| T1-03 | Importance matrix | task score at equal bytes | lint verb only | 0 | Y |
| T1-04 | AWQ, GPTQ, SmoothQuant | task score at equal bytes | lint verbs only | 0 | Y |
| T1-05 | FP8 and FP4 weights for the card | tokens per second ← task score | type ids only; FP8 at run time is BEAT-2X's | P | Y |
| T1-06 | Convert, import, export, compress | bytes, load time ← same output | `apr convert --compress`, `apr import`, `apr export` | R | Y |
| T1-07 | Merge: average, weighted | score on task B ← score on task A | `apr merge --strategy` | R | Y |
| T1-08 | Merge: SLERP | same | `--strategy slerp` | R | Y |
| T1-09 | Merge: TIES | same, three or more models | `--strategy ties --base-model --density` | R | Y |
| T1-10 | Merge: DARE | same | `--strategy dare --drop-rate --seed` | R | Y |
| T1-11 | Merge: task arithmetic, NuSLERP, MultiSLERP, DELLA, Breadcrumbs, SCE | same | parse and run; parameters fixed; not in help (G13) | P | – |
| T1-12 | Merge: passthrough (layer stack) | new depth ← it still answers | parses; passthrough refused outright (G13) | L | – |
| T1-13 | Merge: evolutionary search | best merge weights ← held-out score | code in `aprender-core`; no verb | L | – |
| T1-14 | Merge: greedy soup | score on target task ← base-task score | chain of `apr merge` and `apr eval` | C | – |
| T1-15 | Merge: model stock, DARE-TIES, Karcher mean | same as T1-09 | not found | 0 | – |
| T1-16 | Dense models into a mixture of experts | capacity at equal active work | not found | 0 | – |
| T1-17 | Adapter: bake into the base | tokens per second ← same output | `apr finetune --merge --adapter` | R | Y |
| T1-18 | Adapter: combine several | two skills ← each skill | no `apr` verb | 0 | Y |
| T1-19 | Adapter: extract from a fine-tune | adapter bytes ← the fine-tune's score | not found; a truncated SVD exists in `aprender:crates/aprender-train/src/lora/pissa.rs` | 0 | – |
| T1-20 | Prune: magnitude | zeros ← task score | `apr prune --method magnitude` | R | Y |
| T1-21 | Prune: depth | layers, tokens per second ← task score | `--method depth --remove-layers`; `--analyze` | R | Y |
| T1-22 | Prune: structured, width | bytes ← task score | runs magnitude (G12) | N | Y |
| T1-23 | Prune: Wanda, SparseGPT | task score at equal zeros | runs magnitude (G12) | N | Y |
| T1-24 | Prune: lottery ticket | same | code in `aprender-core`; no verb | L | Y |
| T1-25 | Low-rank factorization | bytes ← task score | not found | 0 | – |

**T2 — training, at most 60 GPU-minutes.**

| # | Technique | Shows (gain ← guard) | `apr` today | Class | Ex. |
|---|---|---|---|---|---|
| T2-01 | LoRA | score on your data ← general score | `apr finetune --method lora`, `--recipe` | R | Y |
| T2-02 | QLoRA | same, in less memory | `--method qlora`, `--quantize-nf4`; `--qlora` is G17 | P | Y |
| T2-03 | Full and top-block tuning | training tokens per second | `--method full`; BEAT-2X cell T2 | P | Y |
| T2-04 | DoRA, rsLoRA, LoRA+, PiSSA, LoftQ, IA3 | score at equal rank | DoRA, PiSSA, rsLoRA, LoRA+ in `aprender-train`; IA3 name only; LoftQ not found; no way in (G16) | L | Y |
| T2-05 | NEFTune | score | one line in the wgpu trainer | ? | Y |
| T2-06 | Prompt and prefix tuning | score with no weight change | not found | 0 | – |
| T2-07 | Classification head | accuracy, F1 | `apr finetune --task classify` | R | Y |
| T2-08 | Distill: standard, progressive, ensemble, from text | small model's score ← share of the teacher's | `apr distill`; default is a fixture (G18) | P | Y |
| T2-09 | Quantization-aware training | score at low bits | code in `aprender-train/src/quant`; no verb | L | Y |
| T2-10 | Quantize then heal; prune then heal | score won back | prune-then-heal chains with T2-01; quantize-then-heal needs T2-02 (BEAT-2X) | P | – |
| T2-11 | Hyper-parameter search | score against default settings | `apr tune` (G19) | P | Y |
| T2-12 | Full pipeline: tune, bake, quantize, judge | all of it, end to end | chain | C | Y |
| T2-13 | One cache of the frozen layers, shared by several runs | training minutes ← the same loss to the bit | not found | 0 | – |

**T3 — hours. Listed, held (Appendix A, D-4).** Preference tuning (L, G22) · RL with a verifier (L, G22) · large-teacher distillation (P) · context extension (0) · continued pretraining (R, `apr pretrain`).

**Counts** `[C]`. In scope 52: R 20, C 3, P 8, N 2, L 7, not found 11, not read 1.

- **Buildable now: 23** (R + C), 44%.
- **Need a change in `apr`: 29.** 18 are wire-ups or part-done (P, N, L, ?). 11 are new work.
- 35 of 52 have an in-process example by name. 17 of those 35 are for techniques outside R and C. The cookbook shows them; the binary does not do them in full.
- 2 of 52 have a recipe on the real binary (T0-02 and T0-13, 3 recipes). Each shows the command works. None measures a gain.
- Unchecked classes: T0-10, T0-11, T1-06, T1-14, T2-03, T2-05, T2-10 and T2-12 were not independently verified at source; EV-00 measures all 52 on the release binary.

### 1.4 What the judge costs `[C]`

**Items needed to show a quality gain.** Each item is judged on the base and on the result. The test is an exact sign test on the items that flip, one-sided at 0.025, power 0.80.

| True gain | No item gets worse | Flips are 2× the gain | Flips are 3× the gain |
|---|---|---|---|
| 2 points | 394 | 843 | 1,244 |
| 5 points | 157 | 337 | 498 |
| 10 points | 78 | 168 | 249 |
| 20 points | 39 | 84 | 124 |

A 100-item set can show a 10-point gain only when almost nothing gets worse. EV-03 sizes the sets from this table.

**Memory held by `apr merge` today** (G14): inputs, base and result, 4 bytes a weight.

| Model | One copy | 2 inputs + base + result | 3 inputs + base + result |
|---|---|---|---|
| 0.8 B weights `[A]` | 3.2 GB | 12.8 GB | 16.0 GB |
| 2 B weights `[A]` | 8.0 GB | 32.0 GB | 40.0 GB |
| Qwen3.5-4B, 4.2045 B | 16.8 GB | 67.3 GB | 84.1 GB |

The peak is higher: the compatibility check clones two models. Measured peak is `[U]`, EV-30.

### 1.5 Five whys, for 1,829 examples that found no bug

1. Why did the examples not catch G12? They never call `apr prune`. They prune a made-up tensor in their own code.
2. Why made-up tensors? So CI finishes in seconds with no model on the runner.
3. Why no model on the runner? No recipe kind could pin one until `cookbook-recipe/v1` (#440).
4. Why did that not fix it? That kind holds one command and no before and after (G10). It can show a verb runs. It cannot show a verb helps.
5. Why does that matter? A verb that does the wrong thing under the right name passes "it runs". **Root cause: nothing in either repo compares a model before and after a named change on the released binary.**

### 1.6 The two lanes

| | Lane C: cookbook worker | Lane A: aprender fixer |
|---|---|---|
| Pulls from | the first row of §3 whose "done when" fails | the oldest open finding, wire-ups first |
| Writes | recipes, receipts, findings | the fix, its contract, its falsifier |
| On a bug in `apr` | commits the recipe as blocked, writes one finding line, takes the next row | – |
| Done when | a release receipt with a verdict | the blocked recipe passes on a clean build of the fix's commit |
| WIP limit | 3 recipes | 2 fixes |
| Never | re-implements a verb to get green; waits on lane A | changes a recipe's claim to make it pass |

Both lanes share one cop and its cap of 4 workers.

Findings follow aprender's rule: one line in aprender's `docs/findings/<session>.jsonl` (`aprender:contracts/findings-ledger-v1.yaml`). The cop mints the ticket, under one aprender epic that carries lane A's budget (D-1).

---

## §2 Invariants (each has a falsifier in §9)

| # | Invariant |
|---|---|
| **I-1** | **Publishing: clean-room CI on the tag is the hard gate, named first.** No row publishes a crate or a model |
| **I-2** | **The real binary.** A recipe runs the published `apr`, or a clean build at an `origin/main` commit for a candidate receipt. Only release receipts count as covered |
| **I-3** | **A real model.** The base is a published model, pinned by sha256 and `hf://` ref, with a licence on the HF-DAILY allowlist. No made-up tensors |
| **I-4** | **Before and after.** The same judge commands run on the base and on the result, on one host, in alternating order. The receipt holds both |
| **I-5** | **One gain, named guards.** A claim names one gain metric with a floor and at least one guard metric with a floor. Verdicts: IMPROVES, NO-GAIN, HARMS, NOT-RUN |
| **I-6** | **Fixed tolerances; noise only hurts.** Speed 2%, size 0, quality 0.5%, as in HF-DAILY-001. Five runs a side. A standard error above half the tolerance is NOT-RUN. A quality gain also needs the sign test of §1.4 |
| **I-7** | **Parameters first.** The recipe's parameters are committed before the run. Every attempt is logged. The held-out set is used once per recipe |
| **I-8** | **No silent fallback.** A GPU recipe whose run used the CPU is NOT-RUN. The receipt names the device and kernel path that ran |
| **I-9** | **Finite.** No NaN or Inf in weights or outputs |
| **I-10** | **Round trip.** The result loads in `apr run` and in the neutral loader HF-DAILY names for its kind |
| **I-11** | **Effort is recorded and bounded.** Wall minutes, peak memory, GPU minutes, training rows. A recipe over its tier's bound is refused |
| **I-12** | **A name does what it says** (aprender). For every value a `--method`, `--strategy` or `--scheme` flag accepts: its output differs from a sibling's on a fixture built to separate them, or `apr` refuses the value by name |
| **I-13** | **Header lines are true.** Every `apr` line in an example header exists on the release binary's surface |
| **I-14** | **Blocked is not red, and not worked around.** A recipe blocked by `apr` is committed with its finding id. No cookbook code re-implements the missing verb |
| **I-15** | **The fix is proven by the recipe.** An aprender PR for a finding carries a candidate receipt of the blocked recipe |
| **I-16** | **The producer does not grade.** Receipts are written by the runner on fleet hosts. Thresholds and eval sets live in gate-owned paths; a change needs a non-author PASS |
| **I-17** | **No leak.** No eval item appears in training or calibration data. Hosted model outputs are never training targets `[O]` |
| **I-18** | **No Python, no hand-written shell outside bashrs** |
| **I-19** | **The ratchet only shrinks.** The count of techniques with no release receipt, and the count of wrong header lines, may only go down |

---

## §3 Rows (one ticket per session; the selector takes the first row whose "done when" fails at `origin/main`)

K̂ is in minutes `[A]`.

**Lane C.**

**W0 — Go and see. No new recipe.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-00** | **Run the list.** For each of the 52 techniques, run the release `apr` on a small pinned model. Record the class from what happened: a distinct output, a refusal, or the same bytes as a sibling | §1.3 is regenerated from the run. Every `[U]` and `?` is gone. Each N, L, 0 and P has a finding line | 150 |
| **EV-01** | **True header lines** (I-13). Extend `check_recipe_argv_surface.sh` to the 243 header lines, subcommand verbs included. Fix or remove the wrong ones | wrong lines 88 → 0; a ratchet file holds the count. README shows one total (G2) | 180 |
| **EV-02** | **The improve kind and its judge.** A recipe kind `cookbook-improve/v1` beside the old one: base, steps, judge commands, claim, effort tier. A shape in `contracts/`. Runner support in Rust (tracked in its own ticket under #445). Receipt fields of §4 | the §9 plants for I-1 and I-4 through I-11 (plus I-2 and I-3 in the runner checks) go RED; a known-good quantize recipe goes GREEN | 300 |
| **EV-03** | **The bench.** Pin one model small enough to merge three ways in memory (§1.4), with a safetensors source, the 4B file already pinned, and Qwen4-35B-A3B at 4 bits (128 GB host only) for T0-01, T0-02, T0-03 and T0-05. Pin eval sets with dev and held-out splits sized from §1.4. Record baselines and noise on both GPU hosts (Qwen4-35B-A3B on the 128 GB host only) | baselines have receipts; every standard error is under half its tolerance; host memory is read from `forjar.yaml` | 150 |

**W1 — T0.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-10** | T0-02, T0-03, T0-07: thinking, sampling, context length. Commit blocked recipe and attempt finding for T0-04 (samplers; feeds AF-08) | 3 receipts with verdicts; blocked T0-04 recipe committed | 120 |
| **EV-11** | T0-01, T0-06: template and stop tokens; system prompt and few-shot. Include a planted broken template (corrupted stop tokens so the clean-stop-rate guard fails) | 2 receipts; the planted template verdicts HARMS | 90 |
| **EV-12** | T0-05: grammar and JSON schema. Gain is the share of outputs that parse | 1 receipt | 90 |
| **EV-13** | T0-08, T0-09: retrieval on a pinned document set; embedding dimension cut | 2 receipts | 150 |
| **EV-14** | T0-10, T0-13: vote over n samples; agent loop. Commit blocked recipes and attempt findings for T0-11 (drafter) and T0-12 (KV-cache quant; feeds AF-04) | 2 receipts; blocked T0-11 and T0-12 recipes committed | 120 |

**W2 — T1, quantize and convert.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-20** | T1-01: four schemes on one base. Add `apr diff --quant-roundtrip` to the judge. Commit blocked recipes and attempt findings for T1-02 (mixed precision) and T1-03 (importance matrix; feeds AF-01) | 4 receipts, ranked by EV; blocked T1-02 and T1-03 recipes committed | 150 |
| **EV-21** | T1-06: convert, import, export, compress. The guard is the same output | 1 receipt per path | 90 |

**W3 — T1, merge and adapters.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-30** | T1-07, T1-08: average, weighted, SLERP. Record peak memory | 3 receipts; measured peak beside §1.4 | 150 |
| **EV-31** | T1-09, T1-10: TIES and DARE with a base | 2 receipts | 150 |
| **EV-32** | T1-11, T1-12: the six unlisted strategies as they stand, and passthrough. Commit blocked recipes and attempt findings for T1-13 and T1-15 (feeds AF-02) | each has a receipt, or a blocked recipe and a finding from an attempt in this row | 120 |
| **EV-33** | T1-17, T1-14: bake an adapter into the base; greedy soup as a chain. Commit blocked recipes and attempt findings for T1-18 (combine adapters) and T1-19 (extract adapter; feeds AF-03) | 2 receipts; blocked T1-18 and T1-19 recipes committed | 120 |

**W4 — T1, prune.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-40** | T1-20, T1-21: magnitude and depth. Run all six method names on one model and compare the bytes. Commit blocked recipes and attempt findings for T1-22, T1-23 and T1-24 (feeds AF-05) | 2 receipts; the byte comparison and blocked T1-22..T1-24 recipes feed AF-05 | 120 |

**W5 — T2.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-50** | T2-01: LoRA from a recipe file (G21), rank 8 and rank 32. Commit blocked recipes and attempt findings for T2-04 (LoRA variants) and T2-05 (NEFTune; feeds AF-06) | 2 receipts; training rows and GPU minutes recorded; blocked T2-04 and T2-05 recipes committed | 180 |
| **EV-51** | T2-02: QLoRA with a 4-bit base — HELD (owned by BEAT-2X-001; do not start until BEAT-2X lands real-model QLoRA) | held (excluded from selector); when opened, a receipt or a blocked recipe and a finding from an attempt in this row | 0 |
| **EV-52** | T2-07: classification head (T2-11 stays held) | 1 receipt, or a blocked recipe and a finding from an attempt in this row | 90 |
| **EV-53** | T2-08: distill with a real backend | a receipt, or a blocked recipe and a finding from an attempt in this row | 240 |
| **EV-54** | T2-10 (prune-then-heal half; quantize-then-heal committed as blocked on T2-02 / BEAT-2X) and T2-12 (full pipeline) | each half has a receipt, or a blocked recipe and a finding from an attempt in this row | 240 |

**W6 — Gates and hand-off.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **EV-60** | **Wire the gates.** The technique ratchet (I-19), receipts required (#442), the README table and an EV table generated from receipts | each gate is seen RED on its plant, then GREEN, in CI | 180 |
| **EV-61** | **Hand-off.** Every proven recipe emits a candidate record in HF-DAILY-001's form | HF-DAILY's line accepts one record end to end | 90 |

**Lane A. Each row opens on a finding from lane C (except AF-09, opened first and before EV-20). The order is by expected gain.**

| Row | Work | Unblocks | Done when | K̂ |
|---|---|---|---|---|
| **AF-09** | **The round trip.** `apr export` keeps the chat template, the tokenizer and the number type. A quantized export loads in the neutral loader. `apr prune` and `apr merge` carry the tokenizer into the result | T1-06, and I-10 for every T1 recipe | two small models go import, export, neutral loader: same prompt tokens, same first 20 greedy tokens. The Hugging Face folder holds tokenizer and template | 360 |
| **AF-01** | **Quantize by sensitivity.** Per-tensor bit widths, then an importance matrix from a calibration pass | T1-02, T1-03 | the blocked recipe beats the uniform 4-bit file's score at equal or smaller size | 480 |
| **AF-02** | **Merge without the memory.** One tensor at a time. Flags for scales, outlier cut and layer ranges. Help lists all 12. Evolutionary search as a verb. Model stock, DARE-TIES, Karcher on a finding | T1-11, T1-12, T1-13, T1-15 | peak memory under 1.5 times one input `[A]`; passthrough stacks layers; the recipes pass | 420 |
| **AF-03** | **Adapter tools.** Extract an adapter from a fine-tune; combine several | T1-18, T1-19 | the extracted adapter, baked back, matches the fine-tune within the quality tolerance | 300 |
| **AF-04** | **Drafter and KV-cache flags** on `apr run` and `apr serve run`. The Qwen3.5 draft block stays with BEAT-2X | T0-11, T0-12 | same text with the drafter on and off; a speed receipt | 300 |
| **AF-05** | **A name does what it says** (I-12). The gate, then the prune methods: call the code that exists, accept calibration data, or refuse by name | T1-22, T1-23, T1-24 | no two method names give the same bytes on the separating fixture | 360 |
| **AF-06** | **Fine-tune methods reachable or refused.** DoRA, rsLoRA, LoRA+, PiSSA, LoftQ, IA3, NEFTune. The untrained-adapter path refuses instead of writing a file | T2-04, T2-05 | each value trains or is refused by name; no path writes an untrained adapter | 360 |
| **AF-07** | **No silent fixture in distill.** A run with no real backend says so in its output and its exit code *(outside the 2,580-minute cap; waits for a new budget from the operator)* | T2-08 | the default run cannot be mistaken for a trained model | 120 |
| **AF-08** | **Samplers.** min-p, typical-p, DRY on `apr run` *(outside the 2,580-minute cap; waits for a new budget from the operator)* | T0-04 | the recipe passes | 240 |

Why AF-09 opens first: a first run on 0.82.0 exported four models and none worked in `llama.cpp`; I-10 would stop every recipe that changes weights.

**Owned elsewhere.** T2-02 on a real model, T2-03, T1-05 and the quantize-then-heal half of T2-10 belong to `BEAT-2X-001`. This spec adds no row for them.

**Opens after AF-03.** T0-14 (control vectors for a harmless habit such as the length of answers). Gain: the habit moves. Guards: task score within its tolerance, and the share of refused harmful prompts on a pinned set does not fall. Removing refusals stays out.

**Held: opens on a finding and the operator's word.** T1-04, T1-16, T1-25, T2-06, T2-09, T2-11, T2-13, and all of T3.

**Coverage path** `[C]`: 23 from lane C alone (with AF-09 required for I-10 on T1) → 38 within lane A's 2,580-minute cap (AF-09 and AF-01 to AF-06; 39 with T0-14 after AF-03) → 40 (41 with T0-14) if the operator opens budget for AF-07 and AF-08 → 45 with BEAT-2X's three plus T2-10 → 52 with the held seven.

---

## §4 How to measure

- **Binary.** The published `apr` for the host, version line and sha256 checked before any step (as `recipes/README.md` already does).
- **Hosts.** The two GPU hosts of G4. GPU steps run under `gpu-q`. No timing is compared across hosts.
- **Order.** Base and result alternate: A B A B A B. One warm-up run a side is thrown away. A throttled run is void.
- **Quality.** `apr eval` on the pinned set. Paired by item. Gain needs the sign test of §1.4 on the held-out split. Parameters are chosen on the dev split only.
- **Speed.** `apr bench`, five runs a side, low = mean ratio minus two standard errors.
- **Size.** Bytes of the file.
- **Receipt.** Version line and binary sha256 · host and device that ran · model sha256 in and out · each command and exit code · per metric: both sides' runs, mean ratio, standard error, low · items, wins and losses · wall minutes, peak memory, GPU minutes, training rows · finite check · neutral-loader check · verdict.
- **Verdict.** IMPROVES: the gain's low meets its floor and every guard's low meets its floor. NO-GAIN: guards hold, gain does not. HARMS: a guard fails. NOT-RUN: a metric is missing, void or too noisy.
- **Each row.** `pmat query` the seam. Write the recipe and its claim first. See the falsifier RED. Feature branch, PR.
- **Tickets.** Cookbook rows go under #445. The cop mints aprender tickets from its workers' findings, under one epic with lane A's budget. Workers never file issues.

---

## §5 Definitions of done, and targets

| Phase | Done when |
|---|---|
| W0 | §1.3 comes from a run; header lines are true; the judge and the bench exist |
| W1 to W5 | every R and C technique has a release receipt; every other one has a finding with an owner |
| W6 | the gates run on every PR; HF-DAILY accepts a record |
| Lane A | each row's blocked recipes pass on a release binary |

| Measure | Today | Target |
|---|---|---|
| Techniques covered, of 52 | 0 | 23 at W5 · 38 within lane A cap (39 with T0-14; 40/41 with new budget for AF-07, AF-08) |
| Techniques with a recipe on the real binary | 2 | 52, or a finding |
| Wrong header lines, of 198 checked | 88 | 0 |
| Totals in the README | 3 | 1, generated |
| Recipes with a receipt from the current release | 0 of 8 | all, within 24 h of a release (target here; release refresh mechanism in #449) |
| Finding to candidate receipt, wire-ups | not measured | median 48 h or less |
| NOT-RUN share of measured recipes, per week | not measured | under 10% |

---

## §6 Budget and routing

- Lane C K̂ **3,270** = W0 780 + W1 570 + W2 240 + W3 540 + W4 120 + W5 750 + W6 270 (EV-51 held, EV-52 T2-07 only). K **3,597**. Andon at **2,878**.
- Lane A K̂ cap stays **2,580** (AF-09 plus AF-01 to AF-06 equal 2,580; AF-07 and AF-08 total 360 minutes outside the cap and wait for a new budget, which only the operator gives). K **2,838**. Andon at **2,270**.
- Both K̂ **5,850**. K **6,435** (1.1 × K̂). Andon at **5,148** (0.8 × K). All `[A]`.
- Per row: K = ⌈1.1 · K̂⌉, andon at 0.8 · K. At andon: WIP commit, draft PR, `PARTIAL(andon)`, list what is left.
- Both lanes run under the one cop `[O]`, on the standing agy loop as aprender's BEAT-2X-001 §6 states it: a sandboxed worker in its own worktree, the cop on the first failed test run, the Advisor in plan mode on the second, halt on the third.
- At most 4 workers at once: up to 3 on lane C, up to 2 on lane A. Lane A workers use their own aprender worktrees. Review and merge in each repo stay with that repo's standing lanes.
- New work pauses when the weekly agy quota is under 15%. Orders go to the controller only.

---

## §7 STOP conditions (stop and report; never work around)

| Stop | When |
|---|---|
| `needs-apr` | a recipe cannot pass because of `apr`. Commit it as blocked, write the finding, take the next row. This stop never halts the lane |
| `silent-fallback` | I-8 fails |
| `not-finite` | I-9 fails |
| `no-round-trip` | I-10 fails |
| `noisy` | a standard error is over half its tolerance. Fix the harness; do not widen the tolerance |
| `leak` | I-17 fails. The recipe and its receipts are void |
| `licence` | a base model or data set is off the allowlist |
| `tier-broken` | a recipe needs more than its tier allows. Move it to its true tier, or hold it |
| `all-blocked` | every open lane C row is blocked. Report the queue; lane A stays capped at 2 workers |
| `needs-operator` | any decision of Appendix A where the default is not wanted |
| always | a waiver, Python, a verb re-implemented in the cookbook, a changed claim after a run, a publish, a force-push, a hand install on a host |

Every stop names the other work that continues.

---

## §8 Final report schema

```
COOKBOOK-EV-001 | row=<EV-nn|AF-nn> | verdict=<MERGED|STOP(reason)|NOOP> | main=<sha> | PR=<url>
cover:    covered=<n>/52 proven=<n> no_gain=<n> harms=<n> not_run=<n> blocked=<n>
recipe:   id=<id> technique=<T?-nn> tier=<T0|T1|T2> apr=<version> host=<h> device=<d>
judge:    gain=<metric> ratio=<mean> low=<v> floor=<v> | guards=<metric:low/floor,...> | items=<n> wins=<n> losses=<n>
effort:   wall_min=<v> peak_gb=<v> gpu_min=<v> rows=<n> ev=<gain per minute>
lanes:    findings_open=<n> oldest_days=<v> fixes_in_flight=<n> headers_wrong=<n>
next:     <row id>
```

---

## §9 Falsifiers (each plant is seen RED before the row may merge)

| Invariant | Plant that must go RED | Control that must stay GREEN |
|---|---|---|
| I-1 | a cookbook recipe or workflow step that runs a publish command (`cargo publish` or model upload) | a recipe that writes a local candidate record only |
| I-2 | a recipe run on a dirty build | the same recipe on the release |
| I-3 | a base whose bytes do not match its sha256 | the pinned file |
| I-4 | a change step that copies the base (verdict must be NO-GAIN) | a real quantize step |
| I-5 | a claim with no guard | the same claim with one |
| I-6 | a judge that returns one constant for both sides | the real judge |
| I-7 | a parameter edited after the first run | parameters committed first |
| I-8 | a GPU recipe forced to the CPU | the same on the GPU |
| I-9 | one NaN written into a tensor | the clean file |
| I-10 | a result with its tokenizer removed | the whole result |
| I-11 | a T1 recipe that takes a gradient step | a T1 recipe that does not |
| I-12 | a method value routed to a sibling's code (checked on the I-12 fixture below) | two values with their own code |
| I-13 | a header line with a flag `apr` lacks | a true line |
| I-14 | a cookbook function that prunes in place of `apr prune` | the blocked recipe with its finding id |
| I-15 | a fix PR with no candidate receipt | one with it |
| I-16 | a receipt signed by the worker | one from the runner |
| I-17 | one eval item, re-wrapped, in the training file | a clean training file |
| I-18 | a `.py` file | none |
| I-19 | a technique removed from the list to raise the share | the list unchanged |

**The I-12 fixture.** A 34 KB model with Qwen4's shape and made-up weights, written by one Rust file, the same bytes every time. 13 `apr` commands run on it in 0.14 seconds, so the check runs in every pull request without a download. Its first plant is the release 0.82.0 itself: `--chat` must change the number of prompt tokens, and there it does not. *(This fixture is for the I-12 PR dispatch check only; recipe measurements still require real models under I-3.)*

**What would prove this spec wrong**

- "23 are buildable now": more than 4 of the 23 fail on the release binary. Reading source was a poor guide, and EV-00 should gate everything.
- "Real models through the binary find bugs": the first 10 recipes produce no finding that an in-process test would have missed.
- "No training first is the best order": after W5 the best gain per minute on any axis belongs to a T2 recipe.
- "The lanes never wait": lane C reaches `all-blocked` before lane A has landed 3 fixes.
- "HF-DAILY's tolerances fit": more than 20% of measured recipes are NOT-RUN for noise.

---

## Appendix A — operator decisions (the default is what this spec assumes)

| # | Question | Default | What the default costs |
|---|---|---|---|
| D-1 | Who files the aprender bugs? | **Ruled 2026-12-24: the dedicated cop.** Workers write findings; the cop mints the tickets, as aprender's `CLAUDE.md` lets a cop do | One more cop mints in aprender. It stays under one epic |
| D-2 | Which small model is the bench? | The smallest Qwen3.5 with a safetensors source, plus Qwen4-35B-A3B at 4 bits (128 GB host only) for T0-01, T0-02, T0-03 and T0-05; EV-03 pins them | Results on a small model may not carry to 4B |
| D-3 | What happens to the 1,829 in-process examples? | They stay as teaching text. Only their header lines change (EV-01). The README says which recipes are proof | Two things called "recipe" in one repo |
| D-4 | Is T3 in? | No. Held | The highest ceiling is not explored here |
| D-5 | May a clean build stand in for a release to unblock a recipe? | Yes, as a candidate receipt. Only release receipts count | Two receipt classes to keep apart |
| D-6 | Who staffs lane A? | **Ruled 2026-12-24: the same cop**, with its own workers in aprender worktrees, rows opened by findings only | Its 4 workers are split across two repos |

## Appendix B — first findings from reading (for the cop; none is filed)

G7, G8 (header lines) · G2 (three README totals) · G6 (header promises what the body does not measure) · G12 (four prune names, one method) · G13 (merge help and fixed parameters) · G14 (merge memory) · G15 (lint verbs with no quantizer) · G16 (trainer methods with no way in) · G17 (untrained adapter) · G18 (fixture by default) · G19 (tune refuses its own flags) · G20 (drafter flags on the wrong verb) · G22 (training code with no verb).

## Appendix C — what was taken from the pasted draft of 12-24, and what was not

**Taken.** The name and the EV order. Two lanes, no workaround, blocked recipe committed, next row. Checks for silent fallback, finite values and round trip (I-8, I-9, I-10). A negative result is a valid close (NO-GAIN). An EV table generated from receipts. These techniques: sensitivity-aware quantization, FP8 and FP4 formats, SmoothQuant, merging one tensor at a time, model stock and Karcher, adapter extract and combine, dense to mixture of experts, low-rank factorization, context extension, preference tuning, RL with a verifier.

**Not taken.**

1. "496 recipes in 34 categories." The tree has 1,829 examples in 37 folders. 496 is one of three totals in the README (G2).
2. "`make gate` as the sole bar." That target checks the README's shape (G9).
3. Rust examples with `#[ignore]` tests. An ignored test gates nothing, and #445 already chose recipes on the published binary.
4. "File a `BUG(aprender)` issue." Workers write findings; cops mint (D-1).
5. The worker on `gemini-4-neon-high`. In the standing config that model is the Advisor in plan mode. Workers are sandboxed `gemini-4-hydrogen-low`.
6. Vendor figures as bars: "1.4 to 2.5×", "+10% top-1", "95 to 99% retention", "≥ 1.4× with a drafter". All `[X]`. Bars come from EV-03's baselines.
7. "Loss drops monotonically over 100 steps." Loss under SGD does not. The bar is a held-out gain by the sign test.
8. Two bugs it names, mis-shaped FP8 scales and a stale shard index: I found no evidence at the commit read. They are things to look for in EV-00, not facts.
9. Wave 3. Held as T3 (D-4).
10. The refusal-removal recipe. Left out: it removes a model's safety behaviour, which is not a quality gain. Control vectors for tone and style stay on the list (T0-14, opens after AF-03 with a refusal-rate guard).

## Appendix D — sources

- apr-cookbook at `f3b97cc`: `README.md`, `CLAUDE.md`, `Cargo.toml`, `Makefile`, `recipes/`, `receipts/`, `contracts/cookbook-recipe-v1.yaml`, tickets #439, #440, #442, #443, #445, #449.
- aprender at `4be74547`: `aprender:contracts/apr-cli-commands-v1.yaml`, `aprender:contracts/apr-recipe-v1.yaml`, `aprender:contracts/findings-ledger-v1.yaml`, `aprender:crates/apr-cli/src/`, `aprender:docs/specifications/BEAT-2X-001-llamacpp-and-unsloth.md`.
- Project doc `marketing/HF-DAILY-001-daily-models-prompt.md` (v2.1): tolerances, licences, neutral loader, hand-off form.
- `[X]` Unsloth's Dynamic 3.0 and 3.1 pages (unsloth.ai/docs), read 2026-12-24: the scheme exists; its figures are not used here.

## Appendix E — the cop's goal line

One line, for the cop's goal file. It holds no host path, account or secret.

```
/goal ROLE dedicated cop for COOKBOOK-EV-001 in paiml/apr-cookbook, with fix workers in paiml/aprender. MISSION run docs/specifications/COOKBOOK-EV-001-hf-model-improvement.md: take the first row whose "done when" fails; lane C always, lane A when a finding opens a row (AF-09 opens first; AF-07 and AF-08 wait for a new budget from the operator). TARGET 23 of 52 techniques covered at W5 and 38 within lane A's 2,580-minute cap (39 with T0-14); wrong header lines 88 to 0; finding to candidate receipt in 48 h, median. WORKERS at most 4 at once, up to 3 on lane C and 2 on lane A, each sandboxed in its own worktree. GUARDRAILS no workaround in the cookbook for a bug in apr; no Python; no publish; no claim changed after a run; thresholds and eval sets change only with a non-author PASS; tickets only under one aprender epic. STOP as §7 says; a third failed test run halts the row with a BLOCKER line to the controller. REPORT the §8 block per row, and one line a day: covered, proven, blocked, findings open.
```
