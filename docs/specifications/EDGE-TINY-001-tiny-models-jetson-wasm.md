# EDGE-TINY-001 — a tiny model, improved on a Jetson, proven in WASM

- Status: PROPOSED v0.2 · 2026-12-24 · owner: Noah Gift
- The ask `[O]` (2026-12-24): a new demo repo for WASM and the Jetson. Goal: improve tiny models and run them. Same ideas as `COOKBOOK-EV-001`.
- It runs beside `COOKBOOK-EV-001`, in this folder. §6 gives the order of work.
- Builds on: `COOKBOOK-EV-001` (the technique list, the improve recipe, two lanes) · `HF-DAILY-001` (tolerances, licences) · aprender #9774 (LIVE-PROF-001, a live WASM profiler) · aprender #7149 (lab lanes).
- The new repo does not exist yet. The first phase, W0, does not need it.
- Below, "this repo" means the new one (D-1), not the cookbook.
- Read at: aprender `cff4a7e2` (0.83.0, main, 12-24; the cited files are unchanged at `824df20c`) and its `v0.82.0` release · apr-present-demos `84a5f35` · tiny-model-ground-truth `ec7d1fd`.
- Paths: `aprender:` and `demos:` name the repo a path is in.
- Ids are stable. A number missing from a list is a row left out of this copy.
- Marks: `[V]` read at the source named · `[M]` measured here, in a cloud sandbox, not on a CI host · `[C]` computed here · `[O]` operator's rule · `[X]` third party · `[A]` estimate · `[U]` not measured; the row that measures it is named.

---

## ELI5

**Goal.** One small repo. It takes a tiny model, makes it better by the cheap methods, and shows the gain where the model will be used: in a browser tab.

**The answer.**

- **The Jetson changes the model.** The native `apr` does the work there: quantize, prune, merge, a short LoRA. By its CI record the box is free 97% of the time.
- **WASM judges the model.** The judge is the aprender inference crate itself, built for the browser. One module, three places: a server, the Jetson, a page.
- **A recipe says what it will show before it runs.** One gain, named guards. The receipt holds before and after.
- **When `apr` cannot do a step,** the recipe is committed as blocked, with one finding line. A fixer lands the fix in aprender. The same recipe proves the fix.

**What the review found, by running it.** The weights were made up. The shapes were those of SmolLM2-135M and 360M.

- **A tab cannot run our engine today.** The browser module stops at the first token, and it refuses our own `.apr` files. Three small faults in aprender cause this. A 46-line scratch patch cures them `[M]`.
- **`apr` quantizes a tiny model and loses its settings.** Whatever the model is, a small Q4_K file says it is a Qwen2. A Llama model gets the wrong rope base, and some get the wrong number of heads. The file loads, runs, and writes other text. A 28-line scratch patch cures it `[M]`.
- **`apr` makes a tiny model bigger, not smaller.** Q4_K turns a 269 MB source into 301 MB. It stores the token table twice, as 32-bit floats. Stored once at 8 bits, the file is 103 MB and runs as fast `[M]`.
- **Small is slow.** In WASM the int8 file runs at 0.32 of the 16-bit file's speed, and int4 at 0.19 `[M]`.
- **Memory is not the wall.** A 360M model peaks between 0.62 and 1.13 GB in the tab `[M]`.
- **The tokens hold.** One module gave the same tokens under three WASM engines, wherever they were compared `[M]`.

**First step.** Four rows. None needs the new repo: fix the browser faults, keep the settings, store the token table once, then run one real model through all three.

**What stops the line.** The real model fails · a changed file that lost its settings · different tokens on two WASM hosts · memory over 2 GiB · a speed above what the memory bus allows · a Jetson job that came from a pull request · engine code written in the new repo.

**Done when.** Each of the 22 techniques in §1.5 has a receipt with a verdict from WASM, or a finding with an owner.

---

## §0 Operating assumptions

1. **The ask** `[O]`. A new, small demo repo. WASM and the Jetson. Tiny models: improve them and run them.
2. **Words.** An *improve step* is an `apr` command that changes a model, or a setting that changes how it is run. The *judge* is the code that runs items through a model and scores them. A *host* is what runs the WASM module: `wasmi`, `wasmtime` or a browser. *Recipe*, *receipt*, *covered* and *proven* mean what they mean in COOKBOOK-EV-001 §0.
3. **Tiers.** T0, T1, T2 and T3 as in COOKBOOK-EV-001. **W** is a change that exists only in the tab.
4. **What was run.** Sandbox sessions on 12-24, on a 2-core x86 machine. No `apr` binary, no real model, no CI host. The model files came from `apr_convert` and `apr_export`, the library calls behind `apr quantize`. The code was aprender main, as it is and with scratch patches. Nothing was pushed.
5. **This spec publishes nothing.** No crate, no model, no page.
6. **Tools.** The published `apr`. `pv` for shapes. `pmat query` for code search. probador for the browser. Two WASM hosts, both Rust crates in the lockfile, so no machine needs one installed: `wasmi`, an interpreter, for the token check; `wasmtime` 48.0.12 or later, a compiler, for scores and speed. No Python. No hand-written JavaScript.
7. **Simple first.** One thread. SIMD128 `[O]`. No WebGPU, no threads, no relaxed SIMD (D-8).

---

## §1 Ground truth (frozen 2026-12-24; ET-00 re-derives §1.3 on a real model)

### 1.1 The device

| # | Fact | Where |
|---|---|---|
| G1 | A Jetson Orin Nano with 8 GB of shared memory. One runner, with the label `jetson` | `aprender:.github/workflows/nightly-gpu.yml:905`; aprender #613, #5254 |
| G4 | Vendor figures: 6 Cortex-A78AE cores, 1.7 GHz, 102 GB/s memory bandwidth in Super mode `[X]` | NVIDIA product and JetPack 6.2 pages, read 12-24 |
| G5 | One CI job uses the box: `edge` in aprender's nightly. Daily at 00:30 UTC, 90 minute limit, group `perf-jetson` | `aprender:.github/workflows/nightly-gpu.yml:904-908` |
| G6 | 10 to 24 Dec, 13.9 days: 16 runs took 541.2 minutes, 2.70% of the window `[C]`. None was green. One job waited 24 h for the runner and was cancelled. The next waited 730.8 minutes | aprender Actions API, read 12-24 |
| G7 | Why it is red (24 Dec): the smoke, the decode and the CPU decode steps fail. The fine-tune step hands `apr finetune` a Q4_K_M file, and `apr` refuses a quantized base. The verb canary needs a variable that is not set | that run's job log |
| G8 | Last numbers on record, 14 Oct, apr 0.71.2, Qwen3.5-2B Q4_K_M on the GPU: 7.1 tok/s, peak RSS 6,857 MB for a 1.2 GB file, on a box with 7,607 MB | aprender #5254, comments of 2026-10-14 |
| G11 | The release ships an ARM `apr` with CUDA: `apr-v0.82.0-aarch64-unknown-linux-gnu-cuda.tar.gz`. Its build keeps the default features, and `training` is one of them | the release's assets; `aprender:.github/workflows/binary-release.yml:436`; `aprender:crates/apr-cli/Cargo.toml:76` |

### 1.2 The engine today

| # | Fact | Where |
|---|---|---|
| G12 | The inference crate has a wasm32 dependency split, and 58 of its files carry a SIMD128 path. The published 0.82.0 type-checks for `wasm32-unknown-unknown` `[M]`. With the schema feature on, main does not build for it: two copies of `getrandom` meet in `ahash` (E0464) `[M]` | `aprender:crates/aprender-serve/Cargo.toml:176`; `aprender:crates/aprender-serve/src/` |
| G13 | Nothing runs it there. The wasm32 check names four other crates, type-checks them, and runs nightly. aprender #7149 records that the inference crate has no WASM path and leaves that out | `aprender:scripts/check_wasm32_core_builds.sh`; `aprender:.github/workflows/nightly-quality.yml:208` |
| G14 | **Fault 1, the clock.** `Instant::now()` stops a browser module. At least 8 calls sit on the two routes a model takes. Seven of them feed only a trace line, yet run with tracing off. The eighth times the load. Guarding these 8 was enough for a Llama shape on both routes `[M]` | `aprender:crates/aprender-serve/src/apr_transformer/generation.rs:57`, `:92`, `:159`; `forward_with_cache.rs:65` beside it; `gguf/loader_apr_quantized.rs:368` and `gguf/inference/generate_quantized.rs:293`, `:389`, `:491` in the same crate |
| G15 | **Fault 2, the memory guard.** It cannot read the size of RAM in a tab, so it refuses every `.apr` on the expanding route | `aprender:crates/aprender-serve/src/contract_gate.rs:541` |
| G16 | **Fault 3, no packed model from bytes.** The packed model is built from a mapped file. A tab has bytes and no file | `aprender:crates/aprender-serve/src/apr/special_tokens.rs:73` |
| G17 | **The token table is stored twice, as 32-bit floats.** The Q4_K writer skips any tensor with `embed` in its name. A tied output head is written as a second full copy. A contract asks for that copy. The packed loader already accepts an empty tied head | `aprender:crates/aprender-core/src/format/converter/infer_q4k_config.rs:106`; `converter/mod.rs:415`; `aprender:contracts/tied-embeddings-v1.yaml:45`; `aprender:crates/aprender-serve/src/gguf/loader_apr_quantized.rs:121` |
| G18 | aprender #2392 saw a small model grow under Q4_K. It fixed the size estimate, not the file | `aprender:crates/aprender-core/src/format/converter/streaming_quantize.rs:526-535` |
| G19 | **On the GGUF route a scheme's name is not what is written.** int8 and fp16 come out as 32-bit floats. Q4_K does too, for the token table and for every row whose width is not a multiple of 256 | `aprender:crates/aprender-core/src/format/converter/gguf_export_config.rs:472`; sizes in §1.3 |
| G20 | The writer marks int4 and int8 with codes 128 and 129. The expanding loader looks for 8 and 9, reads the bytes as floats, and fails. The packed loader reads them | `aprender:crates/apr-format/src/v2/tensor_index_impl.rs:176`, `:181`; `aprender:crates/aprender-serve/src/apr_transformer/mod_dequant_q4k_apr.rs:58`, `:67` |
| G21 | The files behind G14 to G17, G19, G20 and the Q4_K half of G25 are the same, byte for byte, in the 0.82.0 release | compared by hash, 12 files |
| G23 | `apr-present-demos` is the WASM demo repo that exists. It pins a candidate aprender commit by `[patch.crates-io]`, holds byte budgets, and forbids `wgpu`. Its browser test is a hand-written `.mjs` file | `demos:Cargo.toml:24`; `demos:scripts/ci-check-wasm-budgets.sh:10-11`; `demos:tests/e2e/gallery-e2e.mjs` |
| G24 | `tiny-model-ground-truth` is the predecessor. Its claim: every format and runtime gives token-identical greedy output. Status in its README: 0 of 139 checks passing | its `README.md:16-19` |
| G25 | **Quantizing loses the model's settings.** `convert` reads the source's config, hands it to every other scheme's writer, and does not hand it to Q4_K's. That writer puts in Qwen2's own: rope base 1,000,000, norm epsilon 1e-6, context 32,768, and heads as the width over 64. From an `.apr` with no `config.json` beside it, fp16, int8 and int4 lose theirs too. `.apr` and GGUF sources of 4 GiB and more take another path, which copies the settings. Safetensors never does | `aprender:crates/aprender-core/src/format/converter/mod.rs:373`, `:436`; `infer_q4k_config.rs:28`, `:34`, `:71`, `:84-87` and `streaming_quantize.rs:129`, `:424` beside it |
| G26 | aprender builds on Rust 1.93.0. Its own `wasmtime` pin needs 1.95, so nothing there builds it. Version 45.0.3, which the first runs used, has open advisories `[X]`. On the 48 line the patched release is 48.0.12 `[X]`. `wasmi` 2.0.6 builds on 1.93.0 `[M]` and has no advisory `[X]` | `aprender:Cargo.toml:423-431`; `aprender:rust-toolchain.toml`; the RustSec advisory database at `bc59f0e`, 12-24 |

### 1.3 The runs `[M]`

**What ran.** Two models with made-up weights, in the shapes of SmolLM2-135M (134,515,008 weights) and SmolLM2-360M (361,821,120). A 16-bit safetensors source. The library behind `apr quantize` wrote each scheme. The engine was built for `wasm32-unknown-unknown` with SIMD128, no bindings generator, and a scratch patch for faults 1 to 3. It ran under V8 (Node 22.24) and under `wasmtime` 45.0.3, driven from Rust; later under `wasmtime` 48.0.12 and `wasmi` 2.0.6. Greedy, KV cache on, one thread.

**File size.** MB is 10⁶ bytes.

| File | 135M | Share of source | 360M | Share of source |
|---|---|---|---|---|
| 16-bit source | 269.1 | 1.00 | 723.7 | 1.00 |
| `.apr` fp16 | 325.7 | 1.21 | not run | |
| `.apr` Q4_K, today | 301.3 | 1.12 | 563.6 | 0.78 |
| `.apr` int8 | 163.0 | 0.61 | 409.2 | 0.57 |
| `.apr` int4 | 91.7 | 0.34 | 230.3 | 0.32 |
| **`.apr` Q4_K, table once at 8 bits (patch)** | **103.1** | **0.38** | **233.3** | **0.32** |
| GGUF int8, GGUF fp16 | 538.1 | 2.00 | not run | |
| GGUF Q4_K | 560.1 | 2.08 | not run | |

Three quarters of today's 135M Q4_K file is the token table: 226.5 of 301.1 MB by parts `[C]`.

**Speed and memory, 135M.** Forwards a second, median of 3 (one run where marked ¹). *Expanded* turns weights into 32-bit floats on load. *Packed* keeps them as stored.

| File | Route | V8 | `wasmtime` | Native, one thread | Peak tab memory |
|---|---|---|---|---|---|
| fp16 | expanded | 14.99 | 14.84 ¹ | 18.65 ¹ | 1,037.8 MB |
| fp16 | packed | 5.04 | 5.44 | 23.08 | 709.8 MB |
| Q4_K, today | expanded | 17.91 | 17.81 ¹ | 31.73 ¹ | 2,266.8 MB |
| Q4_K, today | packed | 10.11 | 8.96 | 14.10 | 604.1 MB |
| **Q4_K, table once at 8 bits** | packed | **10.69** | **7.68** | 14.01 | **434.3 MB** |
| int8 | packed | 4.82 | 2.95 | 5.99 | 412.4 MB |
| int4 | packed | 2.89 | 2.52 | 3.75 | 395.6 MB |

**360M, packed, V8, one run each.** Q4_K patched: 5.92 forwards a second, 656.9 MB. Q4_K today: 5.55, 1,128.7 MB. int8: 1.75, 961.7 MB. int4: 1.06, 624.5 MB.

**Tokens.** V8 and `wasmtime` gave one token hash in all 7 rows. Native gave the same hash for fp16, int8 and int4. It gave another for Q4_K, on both shapes: the kernels do their sums in another order. `wasmtime` 48.0.12 gave the 45.0.3 hash on the 4 files tried. `wasmi` gave `wasmtime`'s hash on the patched 135M Q4_K file, at 1.17 forwards a second against 9.19.

**Settings lost (G25).** A two-layer Llama shape with 128-wide heads, one prompt.

| File | Settings it carries | First new tokens |
|---|---|---|
| 16-bit | llama, 2 heads, rope base 100,000 | 290 290 290 290 290 344 |
| Q4_K, as `apr` writes it | qwen2, 4 heads, rope base 1,000,000 | 268 63 63 63 477 477 |
| Q4_K, settings kept | llama, 2 heads, rope base 100,000 | 290 290 290 290 290 344 |

The last row came out the same by a 28-line scratch patch and, with no patch, by sending the file down the 4 GiB path (`APR_STREAMING_THRESHOLD=1`). On the 135M shape the 16-bit file, given only the settings that Q4_K writes, picks its own top token at 1 position of 16. So the Q4_K files in the two tables above carry wrong settings: their sizes and speeds stand, and their tokens say nothing about quality.

**All three fixes together.** The 135M Q4_K file keeps its settings, is 103.1 MB, runs native and in WASM, and peaks at 434.3 MB. The 360M file is 233.3 MB and peaks at 656.9 MB.

**The check.** Under `wasmi`, built on Rust 1.93.0 with nothing installed, the two-layer model runs in under 0.1 s. Today's main is red: the `.apr` is refused, and a GGUF stops at the first token. The patch is green: native's tokens on both routes. One planted clock read makes it red again.

**SIMD.** On an earlier one-layer model the SIMD build ran 1.65 times the plain build.

**Module.** 1,643,865 bytes, 425,485 gzipped, with both routes in it and no size work done.

**What this does not show.** Real weights, so nothing about quality. Made-up weights give flat scores, so a small change in a sum flips a token more easily than it would in a real model. A tokenizer or a chat template. A real browser. The Jetson, or any ARM machine. The browser module ran 38 times with no crash.

### 1.4 What fits

- **The tab.** This spec caps it at 2 GiB (I-10). On the packed route 135M takes 0.40 to 0.71 GB and 360M takes 0.62 to 1.13 GB. The expanded route with today's Q4_K file takes 2.27 GB and breaks the cap `[M]`.
- **First load at 50 Mbit/s** `[C]`. Q4_K today 48.2 s. Q4_K patched 16.5 s. int4 14.7 s.
- **Judge time, one side, 168 items of 30 forwards** `[C]`, at the sandbox's V8 speeds. fp16 expanded 5.6 minutes. Q4_K 8.3. int8 17.4. int4 29.1. The Jetson's own speed is `[U]`, ET-04.
- **The memory-bus ceiling** (I-11) `[C]`. 102 GB/s over the bytes read for one token. 135M as 32-bit floats: 189.6 tokens a second. The patched Q4_K file: 989.
- **Merge on the box** `[C]`. `apr merge` holds two inputs, a base and the result as 32-bit floats. 135M needs 2.15 GB. 360M needs 5.79 GB, and 7.24 GB with a third input. The box has 7.6.
- **Distill on the box.** The 2B model took 6.9 GB by itself (G8), and it has another tokenizer. The teacher is the 360M model, and its answers are written first.

### 1.5 The list: 22 techniques for a tab

Class is COOKBOOK-EV-001's reading of `apr`: **R** the verb reaches its own code · **C** a chain of working verbs · **P** partly there · **patch** shown here with a scratch patch. Every row needs AF-W1 to show in a tab. Every Q4_K row needs AF-W2.

| # | Technique | Shows in WASM (gain ← guard) | The change runs | Class | Row |
|---|---|---|---|---|---|
| T0-01 | Chat template, stop tokens | task score ← none | in the tab | R | ET-20 |
| T0-03 | Sampling settings | task score ← none | in the tab | R | ET-20 |
| T0-05 | Grammar and JSON schema | share of outputs that parse ← score, speed | in the tab | R native; no WASM build (F-12) | ET-21 |
| T0-06 | System prompt, few-shot examples | task score ← prompt tokens | in the tab | R | ET-20 |
| T0-07 | Context length | tab memory ← score on long input | in the tab | R | ET-22 |
| T1-01 | Quantize: fp16, int8, int4, Q4_K | bytes ← task score, a speed floor | Jetson | R; settings lost (F-13) | ET-10 |
| T1-02 | Mixed precision: the token table once, at 8 bits | bytes ← task score, speed | Jetson | patch | AF-W3 |
| T1-06 | Convert and compress to `.apr` | bytes on the wire ← same tokens | Jetson | R | ET-31 |
| T1-07 | Merge: average, weighted | score on task B ← score on task A | Jetson | R | ET-41 |
| T1-08 | Merge: SLERP | same | Jetson | R | ET-41 |
| T1-09 | Merge: TIES | same | Jetson | R | ET-41 |
| T1-17 | Bake an adapter into the base | tokens per second ← same tokens | Jetson | R | ET-40 |
| T1-20 | Prune: magnitude | compressed bytes ← task score | Jetson | R | ET-30 |
| T1-21 | Prune: depth | tokens per second ← task score | Jetson | R | ET-30 |
| T2-01 | LoRA on a narrow task | task score ← bytes, speed | Jetson GPU | R | ET-40 |
| T2-07 | Classification head | accuracy ← bytes | Jetson GPU | R | ET-42 |
| T2-08 | Distill from the 360M model | student's score ← share of the teacher's | Jetson GPU | P | ET-43 |
| T2-10 | Heal after prune or quantize | score won back | Jetson GPU | C | ET-44 |
| T2-12 | Full pipeline: tune, bake, quantize, judge | all of it | Jetson | C | ET-44 |
| W-01 | Packed weights from bytes | tab memory ← same tokens | engine | patch | AF-W1 |
| W-02 | SIMD128 build against the plain build | tokens per second ← same tokens | build flag | measured | ET-04 |
| W-03 | KV cache on and off | tokens per second ← same tokens | engine | R | ET-22 |

**Counts** `[C]`. 22 in scope: T0 5, T1 9, T2 5, W 3.

**What quantizing buys here.** Bytes and memory, not speed. Against the expanded 16-bit file, the packed Q4_K file runs at 0.67, int8 at 0.32 and int4 at 0.19 `[M]`. A recipe that claims speed as its gain will verdict NO-GAIN.

**Owned elsewhere, no row here.** Importance matrix and the rest of mixed precision (T1-03, T1-02): COOKBOOK-EV-001 AF-01; AF-W3 is its first slice. The GGUF route (G19): its AF-05, a name does what it says. QLoRA on a real model (T2-02): BEAT-2X-001.

**Held.** Faster int8 and int4 kernels: after AF-W3 the Q4_K file is 1.12 times the int4 file's size and 3.7 times its speed, so they open only if Q4_K cannot hold the score. A vocabulary cut. WebGPU. Threads. All of T3.

### 1.6 Five whys: why a tab cannot run our engine

1. Why does no page run it? It stops at the first token in a browser (G14).
2. Why did nobody see that? Nothing runs it there. The one check type-checks four other crates (G13). This crate type-checks too, and still stops.
3. Why was it not tried? The open plan records that the crate has no WASM path, and leaves it out (G13).
4. Why did a tiny model grow under Q4_K, and lose its settings? No gate compares the file with its source. #2392 saw the growth and fixed the estimate. Two things hid the settings: large `.apr` and GGUF files take a path that is right, and for a small Qwen2 the invented values are the true ones (G18, G25).
5. Why does that repeat? **Nothing runs a tiny model through the real engine in WASM and writes the number down.** One session of doing so found the faults of Appendix B. This repo is that place.

### 1.7 The shape

**Three layers.**

- **Engine.** The aprender inference crate, as a dependency. No engine code is written here.
- **Core.** Pure Rust: recipe, judge, receipt, verdict. 100% line coverage, measured on a native build.
- **Shell.** Generated bindings and the page, on `aprender-present`. One probador test per export.

**One module, three places.** The module is `wasm32-unknown-unknown` with plain exports. A Rust test runs it, under `wasmi` or `wasmtime`. The page runs the same bytes.

| Place | Host | It answers |
|---|---|---|
| An x86 CI runner, every PR | the Rust test · headless Chrome | does it run, is it covered, are the tokens the same |
| The Jetson, from `main` only | native `apr` for the change · the same Rust test for the judge | what a small box does |
| A visitor's tab | the page | the public proof: run it again |

**The hand-off file is `.apr`.** The GGUF route is not used (G19).

**Two lanes**, as in COOKBOOK-EV-001 §1.6. Lane D builds the repo. Lane A fixes aprender.

**Quality is computed once.** One host scores the full set. Each other host re-runs 16 items `[A]` and must match the hash (I-8). The Jetson's minutes go to the change and to speed.

---

## §2 Invariants (each has a falsifier in §9)

| # | Invariant |
|---|---|
| **I-1** | **Publishing: clean-room CI on the tag is the hard gate, named first.** No row publishes a crate, a model or a page |
| **I-2** | **The real binary, the same engine.** Improve steps run the published `apr`, or a clean build at an `origin/main` commit for a candidate receipt. The judge links the aprender inference crate. This repo holds no second runtime |
| **I-3** | **A real model.** Published, pinned by sha256, with a licence on the HF-DAILY allowlist, and a source that is not quantized |
| **I-4** | **Before and after.** The same judge runs on the base and on the result, on one host, in alternating order |
| **I-5** | **One gain, named guards.** Verdicts: IMPROVES, NO-GAIN, HARMS, NOT-RUN |
| **I-6** | **Fixed tolerances; noise only hurts.** Speed 2%, size 0, quality 0.5%, as in HF-DAILY-001. Five runs a side for speed. A standard error over half the tolerance is NOT-RUN. A quality gain also needs the sign test. A speed guard may be a floor in tokens a second, named before the run |
| **I-7** | **Parameters first.** A recipe's parameters are committed before it runs. Every attempt is logged. The held-out items are used once per recipe |
| **I-8** | **Same tokens on every WASM host.** One module and one model file give one token hash in the Rust test on x86, in Chrome on x86, and on the Jetson. A mismatch voids the receipt. Native may differ on Q4_K; the receipt says whether it did |
| **I-9** | **Finite.** No NaN or Inf in weights or outputs |
| **I-10** | **The tab's cap.** The high-water mark of WASM memory is at most 2 GiB, and every receipt records it |
| **I-11** | **Physics veto.** A speed above the memory-bus ceiling of §1.4 voids the receipt |
| **I-12** | **The box is borrowed.** A job on the Jetson runs code from `main` only, by schedule or dispatch, never from a pull request. None runs while aprender's nightly has the box (G5). The limit is 90 minutes. The receipt holds the power mode read back and the temperature at start and end. A throttled run is void |
| **I-13** | **Blocked is not red, and not worked around.** A recipe blocked by `apr` or by the engine is committed with its finding id. No matmul, tokenizer, sampler or loader is written in this repo |
| **I-14** | **The fix is proven by the recipe.** An aprender PR for a finding carries a candidate receipt of the blocked recipe |
| **I-15** | **The producer does not grade.** Receipts are written by the CI runner. Thresholds and item sets live in gate-owned paths; a change needs a non-author PASS |
| **I-16** | **No leak.** No judged item appears in training or calibration data. Hosted model outputs are never training targets `[O]` |
| **I-17** | **The demo-repo standard.** Pure Rust. 100% line coverage on the core. Contracts validate. No Python. No hand-written JavaScript. Shell is bashrs-clean. Nothing private is in the tree |
| **I-18** | **The size ratchet.** The page's gzipped module may only shrink from its recorded baseline, or grow with a non-author PASS |
| **I-19** | **One export, one test.** Every export of the page has a probador test |
| **I-20** | **Smaller means smaller.** A scheme sold as a size gain writes a file smaller than its 16-bit source, or `apr` says so and exits non-zero |
| **I-21** | **A change step keeps the rest.** A quantized, merged or pruned file carries its source's six settings: architecture, heads, key-value heads, rope base, norm epsilon, context. The judge compares them before it runs an item, and a difference voids the receipt |

---

## §3 Rows (one ticket per session; the selector takes the first row whose "done when" fails at `origin/main`)

K̂ is in minutes `[A]`.

**W0 — The kill test. No repo needed. No W1 row starts until ET-00 is GREEN.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **AF-W1** | **Let a tab run the engine** (aprender; G14, G15, G16). Read the clock only when tracing, or through one clock a browser can read. Give the memory guard wasm32's own limit, 4 GiB. Build the packed model from bytes. Add a check that **runs** a small model in a `wasm32-unknown-unknown` module, under the `wasmi` crate, from a Rust test | the check is RED on today's main and GREEN on the PR; both routes give native's tokens on a 16-bit model; the check fails again on a planted clock read | 240 |
| **AF-W2** | **Quantizing keeps the settings** (aprender; G25, I-21). `convert` hands the source's config to the Q4_K writer, as it does to the others. An `.apr` with no `config.json` beside it is read for its own settings. A head count nobody stated is refused, not guessed | a test that is RED on today's main: for fp16, int8, int4 and Q4_K, from safetensors, from `.apr` and from GGUF, all six settings equal the source's; the fixture is a Llama shape with 128-wide heads | 120 |
| **AF-W3** | **The token table once, at 8 bits** (aprender; G17, I-20). The Q4_K writer packs the table and writes a tied head as the empty placeholder the loader already knows. The tied-head contract is amended in the same PR. Same file as AF-W2, so it starts when AF-W2 has merged | a small fixture proves the table is stored once and at 8 bits; the 135M shape's Q4_K file is at most 0.40 of its source; that file loads natively and in the module | 180 |
| **ET-00** | **One real model, end to end.** On an x86 host, SmolLM2-135M-Instruct, pinned by sha256. `apr import`, then fp16, int8, int4, and Q4_K three ways: today's, after AF-W2, after AF-W3. The 16-bit file and the last one through AF-W1's module, with the model's own tokenizer and chat template. The same 20 fixed prompts through `apr run`. Record size, peak WASM memory and perplexity (`apr eval`) | on the 16-bit file the module writes `apr run`'s tokens for all 20 prompts; the 8-bit table costs at most 0.5% in perplexity against the AF-W2 file; §1.3 is redone on real weights. Or a STOP names the step that failed | 120 |

**W1 — The repo, and one piece end to end.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **ET-01** | **Repo and gates.** A workspace on the published aprender crates, or on a pinned candidate commit. It pins its own Rust, 1.95 or later, for `wasmtime` (C-3). CI on self-hosted runners only. Gates: 100% line coverage on the core, `pv validate`, `pmat comply check`, bashrs lint, the size ratchet, a scan for private content, a guard against `.py` and hand-written `.js`. A small `.apr` fixture made by a recipe | each gate is seen RED on its plant, then GREEN | 240 |
| **ET-02** | **The judge and the recipe kind.** Base, steps, judge, claim, tier. The receipt and the verdict rules of §4. All in the core. This is also COOKBOOK-EV-001 EV-02: one kind, one name, built once | the plants for I-4, I-5, I-6 and I-21 go RED; a recipe that copies the base verdicts NO-GAIN | 300 |
| **ET-03** | **The bench.** Pin the base, the 360M sibling, and one narrow task with dev and held-out items (D-4, D-10), sized from COOKBOOK-EV-001 §1.4. Record baselines and noise | each baseline has a receipt; each standard error is under half its tolerance | 180 |
| **ET-04** | **The hosts.** The module in a Rust test on x86, in headless Chrome on x86 by probador, and in the Rust test on the Jetson by a dispatch from aprender (D-5). `wasmi` for tokens, `wasmtime` for speed. SIMD and plain builds (W-02) | one token hash on all three (I-8); the Jetson run obeys I-12 | 180 |
| **ET-10** | **Quantize** (T1-01). Four schemes on the 135M base, judged in WASM. The page shows before and after | one receipt per scheme, with a verdict; the page replays the held-out items and matches the hash | 180 |

**W2 — T0, in the tab.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **ET-20** | T0-01, T0-03, T0-06: template and stop tokens; sampling; system prompt and few-shot. Include a planted broken template | 3 receipts; the plant verdicts HARMS | 120 |
| **ET-21** | T0-05: grammar and JSON schema. Answers held to the task's labels. Blocked today by F-12; the fix opens a lane A row | 1 receipt | 120 |
| **ET-22** | T0-07, W-03: context length; KV cache on and off | 2 receipts, with tab memory | 90 |

**W3 — T1, on the Jetson.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **ET-30** | T1-20, T1-21: prune by magnitude and by depth | 2 receipts | 120 |
| **ET-31** | T1-06: `.apr` with compression, for delivery | 1 receipt: bytes on the wire, load time, same tokens | 90 |

**W4 — T2, on the Jetson's GPU. At most 60 GPU-minutes a recipe.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **ET-40** | T2-01, T1-17: LoRA on the narrow task, from a recipe file. Bake. Quantize. Judge | the headline receipt: a verdict on score, with bytes and a speed floor as guards; the adapter's weights moved | 240 |
| **ET-41** | T1-07, T1-08, T1-09: merge two tunes from ET-40. Record peak memory | 3 receipts or findings; the peak sits beside §1.4 | 180 |
| **ET-42** | T2-07: a classification head | a receipt or a finding | 120 |
| **ET-43** | T2-08: distill from the 360M sibling. The teacher's answers are written first, then it is unloaded | a receipt or a finding | 240 |
| **ET-44** | T2-10, T2-12: heal after prune or quantize; the full pipeline as one recipe | 2 receipts or findings | 180 |

**W5 — The page, and the hand-off.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **ET-50** | **The page.** Pick the base or the improved model. Run the held-out items. Show score, tokens per second, bytes, memory, and the expected hash. It reads a file the visitor drops on it, or one served beside it, and calls no server. It takes LIVE-PROF-001's race row when aprender #9774 lands | one probador test per export; the size ratchet holds | 300 |
| **ET-51** | **Hand-off.** Each proven recipe emits a candidate record in HF-DAILY-001's form, and a generated cookbook recipe | HF-DAILY's line accepts one record | 90 |
| **ET-52** | **The Jetson's browser.** Opens when the Jetson has a browser (C-2) | the page's numbers from the Jetson, beside `wasmtime`'s | 120 |

**Coverage path** `[C]`: 2 of 22 at W0 → 4 at W1 → 9 at W2 → 12 at W3 → 20 at W4 → 22 when the schema feature builds for WASM (F-12) and `apr distill` runs a real teacher (COOKBOOK-EV-001 G18).

---

## §4 How to measure

- **Binaries.** The published `apr` for the host: version line and sha256 checked before any step. The module: its sha256, the host's name and version.
- **Order.** Base and result alternate: A B A B A B. One warm-up a side is thrown away.
- **Quality.** The judge in WASM, greedy, one pass a side. Paired by item. A gain needs the sign test on the held-out items. Parameters are chosen on the dev items only.
- **Speed.** Forwards per second in WASM, five runs a side. Low = mean ratio minus two standard errors. A `wasmtime` number is labelled `wasmtime`; it is never called a browser number.
- **Size.** Bytes of the model file, beside the bytes of its 16-bit source. **Memory.** The high-water mark of WASM memory, in bytes.
- **The device.** The power mode is read back. Temperature at start and end. No job while aprender's nightly has the box.
- **Receipt.** `apr` version and sha256 · module sha256 · host, host version, device · model sha256 in and out · the six settings in and out · each command and exit code · per metric: both sides' runs, mean ratio, standard error, low · items, wins, losses · token hash per host, and native's · peak WASM memory · wall minutes, peak host memory, GPU minutes, training rows · power mode, temperatures · finite check · verdict.
- **Verdict.** IMPROVES: the gain's low meets its floor and every guard's low meets its floor. NO-GAIN: the guards hold, the gain does not. HARMS: a guard fails. NOT-RUN: a metric is missing, void or too noisy.
- **Each row.** `pmat query` the seam. Write the recipe and its claim first. See the falsifier RED. Feature branch, PR.
- **Tickets.** Findings follow aprender's rule: one line in its `docs/findings/`. Tickets go under one aprender epic, after a look for an open one. A search on 12-24 found none for the faults of Appendix B.

---

## §5 Definitions of done, and targets

| Phase | Done when |
|---|---|
| W0 | a real 135M model writes `apr run`'s tokens in a browser module, on aprender main with no patch; its Q4_K file keeps its settings and is at most 0.40 of its source |
| W1 | the gates run; the judge exists; one model is quantized, judged on three hosts, and shown on the page |
| W2 to W4 | every technique of §1.5 has a receipt, or a finding with an owner |
| W5 | the page passes its tests; HF-DAILY accepts a record |

| Measure | Today | Target |
|---|---|---|
| Real models that write tokens in a browser module, no patch | 0 | 1 at W0 · 2 at W1 · 4 at W4 |
| Quantized files that keep all six settings: 4 schemes from 3 kinds of source | 6 of 12 `[M]` | 12 of 12 at W0 (scratch patch: 12 `[M]`) |
| Q4_K file of the 135M shape, share of its 16-bit source | 1.12 `[M]` | 0.40 or less at W0 |
| Techniques covered, of 22 | 0 | 2 at W0 · 4 at W1 · 12 at W3 · 20 at W4 · 22 with the two fixes of §3's coverage path |
| Same tokens on every WASM host | V8 and `wasmtime`, 7 of 7 `[M]` | 3 hosts, every receipt |
| Peak tab memory, packed Q4_K | 0.60 GB at 135M, 1.13 GB at 360M `[M]` | under 0.50 and 0.75 GB after AF-W3; under 2 GiB always |
| Engine module, gzipped | 425,485 bytes `[M]` | baseline set at ET-01; only shrinks |
| This repo's Jetson job, green days of the last 7 | no job yet (aprender's: 0 of 16 runs) | 6 or more |
| Wait for the Jetson runner | 24 h and 12.2 h on record (G6) | under 20 minutes, 6 days of 7 |
| Recipe merged to device receipt | not measured | median 24 h or less |
| Finding to candidate receipt | not measured | median 48 h or less |
| NOT-RUN share of measured recipes, per week | not measured | under 10% |
| Core line coverage | – | 100.00% |

---

## §6 Budget and order

- W0 K̂ **660** = AF-W1 240 + AF-W2 120 + AF-W3 180 + ET-00 120. W1 K̂ **1,080**. The first slice is both: **1,740**.
- All rows K̂ **3,750** = W0 660 + W1 1,080 + W2 330 + W3 210 + W4 960 + W5 510. K **4,125** (1.1 × K̂). Andon at **3,300** (0.8 × K). All `[A]`.
- **The date.** aprender 0.83.0 is due 31 December. AF-W1, AF-W2 and AF-W3 merge by 29 December 12:00 UTC, so that it carries them. Then ET-01 builds on published crates.
- Per row: K = ⌈1.1 · K̂⌉, andon at 0.8 · K. At andon: WIP commit, draft PR, `PARTIAL(andon)`, list what is left.
- **Order of work.** This spec's W0 first, then its W1. COOKBOOK-EV-001 EV-00 and EV-01 run beside it from day one; they need nothing from here. EV-02 is not built twice: it adopts ET-02. After W1, take the first open row of either spec, this one first.
- **At most 2 open aprender requests at a time:** AF-W1 and AF-W2 first, then AF-W3. One job at a time on the Jetson.
- Review and merge follow each repo's own rules. This spec's rows wait on the Jetson's runner; they do not fix it.

---

## §7 STOP conditions (stop and report; never work around)

| Stop | When |
|---|---|
| `kill` | ET-00 fails on the real model. No repo is created. Report the step, the number and the cause |
| `needs-apr` | a recipe cannot pass because of `apr` or the engine. Commit it as blocked, write the finding, take the next row. This stop never halts the lane |
| `not-portable` | I-8 fails: two WASM hosts give different tokens |
| `over-cap` | I-10 fails. The model waits; the cap does not move |
| `physics` | I-11 fails |
| `not-finite` | I-9 fails |
| `noisy` | a standard error is over half its tolerance. Fix the harness; do not widen the tolerance |
| `leak` | I-16 fails. The recipe and its receipts are void |
| `licence` | a base model or a data set is off the allowlist |
| `device` | the runner does not answer in 20 minutes, the job would meet aprender's nightly, or the box is throttled. Report it. A timing run never moves to another host |
| `needs-operator` | the repo (D-1), or any decision of Appendix A where the default is not wanted |
| always | a waiver, Python, hand-written JavaScript, engine code in the repo, a claim changed after a run, a publish, a force-push, a hand install on a host, an address, account or private path in the tree |

Every stop names the other work that continues.

---

## §8 Final report schema

```
EDGE-TINY-001 | row=<ET-nn|AF-Wn> | verdict=<MERGED|STOP(reason)|NOOP> | main=<sha> | PR=<url>
cover:    covered=<n>/22 proven=<n> no_gain=<n> harms=<n> not_run=<n> blocked=<n>
recipe:   id=<id> technique=<T?-nn|W-nn> tier=<T0|T1|T2|W> apr=<version> model=<sha256 prefix>
judge:    gain=<metric> ratio=<mean> low=<v> floor=<v> | guards=<metric:low/floor,...> | items=<n> wins=<n> losses=<n>
size:     bytes=<n> source_bytes=<n> share=<v> settings_equal=<n>/6
wasm:     host=<wasmi|wasmtime|chrome> version=<v> module_sha=<prefix> token_hash=<h> hosts_equal=<n>/<n> native_equal=<yes|no> peak_bytes=<n> fwd_per_s=<v>
device:   host=<h> power=<mode> temp_c=<start>/<end> wall_min=<v> gpu_min=<v> wait_min=<v>
lanes:    findings_open=<n> oldest_days=<v> fixes_in_flight=<n>
next:     <row id>
```

---

## §9 Falsifiers (each plant is seen RED before the row may merge)

| Invariant | Plant that must go RED | Control that must stay GREEN |
|---|---|---|
| I-2 | a judge built on a second runtime | the judge on the aprender crate |
| I-3 | a base whose bytes do not match its sha256 | the pinned file |
| I-4 | a change step that copies the base (verdict must be NO-GAIN) | a real quantize step |
| I-5 | a claim with no guard | the same claim with one |
| I-6 | a judge that returns one constant for both sides | the real judge |
| I-7 | a parameter edited after the first run | parameters committed first |
| I-8 | one host fed a model with one weight changed | all hosts on the same file |
| I-9 | one NaN written into a tensor | the clean file |
| I-10 | today's Q4_K file on the expanding route (2.27 GB `[M]`) | the same file on the packed route |
| I-11 | a receipt whose speed is twice its ceiling | a measured receipt |
| I-12 | a Jetson job triggered from a pull request; a dispatch at 00:45 UTC | a dispatch on `main` at 12:00 UTC |
| I-13 | a dot product written in this repo | the blocked recipe with its finding id |
| I-14 | a fix PR with no candidate receipt | one with it |
| I-15 | a receipt signed by the worker | one from the runner |
| I-16 | one held-out item, re-wrapped, in the training file | a clean training file |
| I-17 | a `.py` file; a hand-written `.js` file; a core line with no test; a private address in a doc | none of them |
| I-18 | a module 1 KB over the baseline | the baseline module |
| I-19 | a new export with no test | an export with its test |
| I-20 | today's Q4_K writer on the 135M shape | the AF-W3 writer |
| I-21 | today's Q4_K writer on a Llama config | the AF-W2 writer |

**What would prove this spec wrong**

- "Three small fixes let a tab run the engine": after AF-W1 the real model fails to load in a browser module, or writes other tokens than `apr run` on the 16-bit file.
- "The lost settings hurt a real model": ET-00 shows today's Q4_K file within 0.5% of the AF-W2 file in perplexity.
- "The 8-bit table costs nothing": ET-00 shows perplexity worse by more than 0.5%. Then store the table once at 16 bits: 0.49 of the source `[C]`.
- "Same tokens on every WASM host": the hash differs on ARM or in Chrome in any of the first 10 receipts.
- "`wasmtime` tells us about tabs": Chrome's speed over `wasmtime`'s falls outside 0.5 to 2.0 on x86. V8 under Node gave 0.93 to 1.63 `[M]`.
- "The Jetson is free enough": this repo's job waits over 20 minutes for the runner on more than 1 day in 7.
- "Cheap methods help a tiny model in a tab": after W3 no recipe verdicts IMPROVES on any axis.
- "60 GPU-minutes of LoRA buys 10 points on a narrow task": ET-40 verdicts NO-GAIN at 168 items.
- "A small repo is the simple way": after W1, more than 30% of lane D's minutes go to gates and plumbing.

---

## Appendix A — operator decisions (the default is what this spec assumes)

| # | Question | Default | What the default costs |
|---|---|---|---|
| D-1 | The repo: name, and who creates it | `paiml/apr-tiny-edge`, public. Created by the owner, or on his word, **after ET-00 is GREEN** | W1 waits for that word |
| D-2 | Which of the two specs goes first? | This one: W0, then W1. COOKBOOK-EV-001 EV-00 and EV-01 run beside it | The 51-technique sweep starts later |
| D-4 | Which model first? | SmolLM2-135M-Instruct, Apache 2.0 `[X]`. Its 360M sibling second. The smallest Qwen 3.5 waits for a from-bytes path for its architecture `[U]` | The first receipts are not on the Qwen family |
| D-5 | How does the Jetson get the job? | A dispatch-only workflow in aprender, which already uses the box, checks out this repo's `main` | One more workflow in aprender |
| D-6 | Where do receipts live? | Outside the public tree. The repo holds claims and expected hashes | An outsider cannot audit a device number; they can only re-run |
| D-7 | Does the page go on interactive.paiml.com? | Not in this spec. It is served locally and in CI | The site needs a budget class for a 425 KB engine and a model of 100 MB. That is the site's decision |
| D-8 | T3, WebGPU, threads, a vocabulary cut, faster int8 and int4 | Held. Each opens on a finding and the operator's word | The highest ceilings are not explored here |
| D-9 | The predecessor, `tiny-model-ground-truth` | Left as it is. Its claim lives on as I-8 | Two repos with "tiny" in the name until one is archived |
| D-10 | Which narrow task? | Banking77: short customer questions, 77 intents, 10,003 to train and 3,080 held out, CC BY 4.0 `[X]`. Scored by exact match | English only, one domain. The page must carry the attribution |

## Appendix B — findings (none is filed yet)

| # | Finding | Evidence | Goes to |
|---|---|---|---|
| F-1 | The engine stops at the first token in a browser module: "time not implemented on this platform" | G14; 3 runs of 3 | AF-W1 |
| F-2 | In a tab the memory guard refuses every `.apr` on the expanding route | G15; 4 files of 4 | AF-W1 |
| F-3 | The packed model cannot be built from bytes | G16 | AF-W1 |
| F-4 | Q4_K makes the 135M shape 12% bigger than its source | G17; §1.3 | AF-W3 |
| F-5 | On the GGUF route int8 and fp16 write 32-bit floats, twice the source's size | G19; §1.3 | COOKBOOK-EV-001 AF-05 |
| F-6 | The expanding loader cannot read the int4 and int8 files `apr` writes | G20; "Embedding len 7077889 != 28311552" | COOKBOOK-EV-001 AF-05 |
| F-7 | A GGUF written straight from safetensors holds no context length, and our own loader refuses it | §1.3's run | COOKBOOK-EV-001 AF-05 |
| F-8 | int8 and int4 run at 0.32 and 0.19 of the 16-bit file's speed in WASM, and at 0.26 and 0.16 of it natively | §1.3 | held (§1.5) |
| F-9 | Q4_K gives other tokens in WASM than native on made-up weights | §1.3 | ET-00 settles it on real ones |
| F-10 | Nothing runs the inference crate as WASM, so F-1 to F-3 went unseen. #7149's note that it has no WASM path is out of date | G13 | AF-W1 |
| F-11 | The Jetson nightly asks `apr finetune` to train a quantized file, and runs a canary whose variable is not set. Red 16 runs of 16 | G7 | aprender's GPU nightly |
| F-12 | With `structured-output` on, the inference crate does not build for `wasm32-unknown-unknown`: `ahash` finds two `getrandom` builds (E0464) | a clean build in the scratch setup | ET-21 |
| F-13 | **Quantizing loses the settings**, in 6 cases of 12. A Q4_K file from safetensors, or from an `.apr` or GGUF under 4 GiB, always says Qwen2. From an `.apr` with no `config.json` beside it, fp16, int8 and int4 lose theirs, and our own loader refuses the file. The Q4_K cases are silent: the file runs and writes other text | G25; §1.3 | AF-W2, the most harmful of the list |
| F-14 | aprender's lock holds `wasmtime` 48.0.7, behind the patched 48.0.12 `[X]`. Nothing there builds it | G26 | aprender, low |

**For COOKBOOK-EV-001.** F-13 voids any Q4_K receipt on a small model that is not a Qwen2 until AF-W2 lands. Until then, `APR_STREAMING_THRESHOLD=1` with an `.apr` source keeps the settings `[M]`. Whether a file already published has this fault is `[U]`. Its T1-01 row says quantizing buys bytes and tokens a second. F-4, F-5 and F-8 say otherwise for tiny models. Its G17 asks whether the release can train: by its build command, yes (G11). EV-00 starts from these.

## Appendix C — what the hosts need

- **C-2.** Later: a browser on the Jetson, for ET-52.
- **C-3.** Rust 1.95 or later on the runner that builds the judge. Which runner a new repo lands on, and its Rust, is `[U]`; ET-01 asks the box. Until then `wasmi` checks tokens and Chrome gives speed.
- **Not needed.** A WASM runtime installed on any host.

## Appendix D — sources

- aprender at `cff4a7e2` and at `v0.82.0`: the paths named in §1; issues #613, #2392, #5254, #7149, #9774; the `edge` job's log of 2026-12-24; the 0.82.0 release assets.
- apr-present-demos at `84a5f35`; tiny-model-ground-truth at `ec7d1fd`.
- `COOKBOOK-EV-001`, in this folder.
- `[X]` NVIDIA, Jetson Orin Nano Super Developer Kit page and "JetPack 6.2 Brings Super Mode", read 2026-12-24.
- `[X]` Hugging Face, the SmolLM2-135M-Instruct and PolyAI/banking77 cards, read 2026-12-24.
- `[X]` The RustSec advisory database at `bc59f0e`, read 2026-12-24.
- `[M]` The sandbox sessions of §1.3. Their logs and scratch patches are not in this repo.
