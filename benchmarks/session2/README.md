# benchmarks/session2: scripts of the session2 experiments

These are the scripts that produced the session2 results. Each experiment's README is in `results/session2_<name>.md`. The raw data is in `results/raw/session2_<name>/`. Third-party sources, licences and attributions are in `results/session2_sources.md`.

## The folder layout the scripts expect

The scripts ran from `session2/<experiment>/` inside the project folder. They find the project root two folders up (`ROOT = <script folder>/../..`). The spec files and some commands also name `session2/...` paths. So to rerun a script, first recreate that layout in a project folder:

```powershell
# from the project root (the folder that holds benchmarks\, models\, tools\)
New-Item -ItemType Directory -Force session2 | Out-Null
Copy-Item -Recurse -Force benchmarks\session2\* session2\
# inputs that live in results/raw in this package, for example the kept-token lists of the pruned head:
Copy-Item results\raw\session2_prune\keep*.txt session2\exp_prune\
```

The main repository's layout is also needed (see "reproduce" in the main README): `models/` with the model files, `tools/llama.cpp-b13024/` (official CPU build), `tools/src/llama.cpp-b13024/` (unpacked source, archive SHA256 in `results/build_info.md`), `.venv/` with cmake and ninja, and Visual Studio 2022 Community for the C++ tools. The speed runners import `benchmarks/phase2/stats_helpers.py` from the main repository.

## Inputs made by the main repository's scripts

| file | made by |
|---|---|
| `models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf` (SHA256 `47dfade10633c1a10cd51aa8b3bd495cefaeea6396168ddaf35fb4d8e90d7e82`, 2,472,877,152 bytes) | `benchmarks/setup/download.ps1` (from the Hugging Face repository PowerInfer/SmallThinker-4BA0.6B-Instruct-GGUF) |
| `models/variants/SmallThinker-4B-A0.6B-head-q4_0.gguf` (SHA256 `eca48e5bbea9d9ea3e81abcab1b18fa95ef1f591396b235d5f9496dfcbb72d6c`, 2,412,710,496 bytes) | `python benchmarks\phase3\make_head_variants.py` |
| `models/variants/kld_text.txt` (the 12,288-token KL text) | `python benchmarks\phase3\kld_compare.py text` (needs `benchmarks/quality/data` from `benchmarks\quality\fetch_data.py`) |
| `models/variants/kld_base_st_orig.bin` (reference logits of the original file) | `python benchmarks\phase3\kld_compare.py base models\SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf st_orig` |
| `tools/build/uninstrumented/` (unmodified self-built b13024 static libraries, for the C++ tools) | `powershell benchmarks\profiling\build.ps1 -Variant uninstrumented` (it configures with `LLAMA_BUILD_SERVER=OFF`; whether it fetches the web UI was not checked; add `-DLLAMA_USE_PREBUILT_UI=OFF` when you run it, see "Build notes") |

The SHA256 values above are from session2's `MODEL_HASHES.md` (computed by `tools/hash_models.py`).

## Files in this folder

| path | what it is |
|---|---|
| `requirements.txt` | numpy 2.5.5, used only by `exp_head/powerinfer_pred.py` and `exp_head/union_static_pred.py` (installed in a separate `session2/.venv`). |
| `window_0124.ps1` | The timing window of 01:24: runs `exp_gap/gap_ab.py run` (this first run stopped at launch 7, see `results/session2_gap.md`), then the two `exp_sparse` replay runs. Deletes the project's timing lock file at the end. |
| `window_gap2.ps1` | The timing window of the `exp_gap` rerun (01:31). Deletes the timing lock file at the end. |
| `tools/` | `gguf_set_u32.py` (copy a GGUF and change one uint32 metadata value), `gguf_add_pruned_head.py` (add the pruned output head to a GGUF), `gguf_meta.py` (read GGUF metadata; used by the other two), `hash_models.py` (wrote session2's `MODEL_HASHES.md`). |
| `calc/` | `framing.py`: the first-principles arithmetic (no measurements). |
| `exp_topk/`, `exp_prune/`, `exp_gap/`, `exp_sparse/`, `exp_head/` | The scripts of each experiment. See each README for the exact commands. |
| `exp_tier/` | The tiered-head scripts (`results/session2_tier.md`): patch scripts (tiered v1 and patch v2), the three build scripts (unmodified source, tiered v1, v2), the stock-file test and check scripts, the two timing runners with their window scripts, and the 3 prompts of check A. `build_stock.ps1` builds only `llama-perplexity` and `llama-completion`; the `llama-bench` used by the `b_st_*` timing cells was built later in the same build folder by a command that is not in any script (its build log shows the 4 extra build steps). |
| `exp_nr_quant/` | Part one of `results/session2_b0.md`: `run_part1.py` (the `--no-repack` KL check and the requantized experts; KL only). |
| `exp_b0/` | The timing window of B0 (the built up-skip op in `llama-bench`, `results/session2_b0.md`) and S0 (`results/session2_speculation.md`): `b0_window.py` and its `prompts.json`. |
| `exp_s1/` | The speculation sweep (`results/session2_speculation.md`): `s1_window.py`, `make_prompts.py`, `prompts.json`, and the two post-hoc scripts `analyze_s1.py` and `check_kept.py`. |
| `exp_100/` | The push for 100 tokens/s (write-up: `docs/REACHING_100.md`, not under `results/`): the rules of the confirm run (`README.md`), two probe scripts, `server_confirm.py` and `summarize.py`. Unlike the other experiments, its raw data is inside the folder (`probe/`, `probe2/`, `confirm/launches.jsonl`). |
| `exp_100q/` | Past 100 tokens/s on code edits with Qwen2.5-Coder and n-gram speculation (write-up: `papers/06-qwen-coder-edit-speculation.md`): the rules of the confirm run (`README.md`), probe, confirm, resume and demonstration scripts, the grading copy of the quality script, the three edited files (`inputs/`) and the raw data. |
| `kernel_sparse/` | The sparse up op (`results/session2_sparse.md`, "Exactness of the built op"): the change as a diff against b13024, `apply_sparse.py` (the same change by anchored edits), `make_diff.py`, `prepare_source.ps1`, `build_sparse.ps1`, the test runner `run_tests.py`, the three check V scripts and the greedy prompt. |

## Changes made to the scripts for this package

Six changes:
- The seven build scripts (`exp_prune/build_pruned.ps1`, `exp_sparse/build.ps1`, `exp_head/build.ps1`, `exp_tier/build_stock.ps1`, `exp_tier/build_tiered.ps1`, `exp_tier/build_tiered2.ps1`, `kernel_sparse/build_sparse.ps1`) name the Visual Studio `vcvars64.bat` through `$env:ProgramFiles` instead of a literal drive path.
- `exp_prune/build_pruned.ps1`, `exp_tier/build_tiered.ps1` and `kernel_sparse/build_sparse.ps1` configure with `-DLLAMA_USE_PREBUILT_UI=OFF` (marked in the scripts). The builds that ran did not have it (see "Build notes"). `exp_tier/build_stock.ps1` and `exp_tier/build_tiered2.ps1` already had it.
- `exp_topk/kld_s2.py`: in six regular expressions `:` is written as `[:]` (the same match; checked on the seven KL outputs in this package), so that the package has no text that looks like a drive path.
- `tools/hash_models.py`: the file list is the six-file list that wrote the hashes used here. A seventh entry, for a model of a later, unfinished experiment, was added to the original afterwards and is left out.
- `exp_tier/tier_ab2.py`: one marked comment line at the top on `tier_ab.py` (`benchmarks/session2/DISCLOSURES.md` item 24); without it the file is the one whose SHA256 was logged before the repeat run.
- `tools/gguf_add_pruned_head.py`: the docstring now says what the checks do: 256 bytes at offsets 0 and 4096 of each original tensor, plus a hash of the kept rows. The original docstring claimed sampled hashes of the start, middle and end of each tensor and a full hash of `output.weight`. The code is unchanged (marked in the docstring).

The scripts of `exp_nr_quant/`, `exp_b0/` and `exp_s1/` are unchanged (their SHA256 values are in `benchmarks/session2/DISCLOSURES.md` item 30).

The runners `exp_nr_quant/run_part1.py`, `exp_b0/b0_window.py` and `exp_s1/s1_window.py` write the project's lock file `TIMING_LOCK.txt` and delete it at the end. They refuse to start while a lock under 3 hours old exists, and overwrite an older one without asking.

Not included: `exp_head/headana.cpp` (it now holds code of a later, unfinished experiment), built programs, model files, the downloaded text, the large binary dumps, and the withheld derived files listed in `results/session2_sources.md`.

## The patches

| file | what it is | use it for |
|---|---|---|
| `patches/llama-b13024-pruned-tiered-head-v2.patch` | **patch v2**: the pruned-head change plus an optional low-bit tail (tiered head) and the guards G1 to G5 below. 3 files under `src/`. Made from `session2/exp_tier/apply_patch_tiered2.py`. | the patch to use |
| `patches/llama-b13024-pruned-head.patch` | **patch v1**: the pruned-head change that produced every measurement in `results/session2_prune.md` and the `pr_*` cells of `results/session2_gap.md`. No guards. | reproducing those measurements only; **do not use it with backend sampling** (`-bs` or `"backend_sampling": true` would return row indices, not token ids) |

Both apply inside the b13024 source root (`git apply <patch>`). Patch v2 was checked here only by applying it to clean copies of the 3 files and comparing the result byte for byte with the v2 source tree that was built (identical). A pruned file (`tools/gguf_add_pruned_head.py`) works with both patches. Tiered files are made by a tool of a later experiment that is not in this package.

### Which measurement used which patch version

| measurement | patch | where |
|---|---|---|
| pruned-head speed runs (`prune20261207T010456`) and the online KL check of the pruned head | v1 | `results/session2_prune.md` |
| real-text run (`gap20261207T013106`, cells `pr_*`) | v1 | `results/session2_gap.md` |
| the main project's 30-question runs with the pruned file (head off control, head on twice) and with the tiered file | patch v1 (pruned file); tiered v1 (tiered file; `apply_patch_tiered.py`, not published as a patch file) | main project's quality pages; check B shows v2 gives byte-identical logits to patch v1 and to tiered v1 with the head on, so these answers carry over to v2 through identical logits (not re-run) |
| tiered head: online KL check, stock-file test, first timing run (not used) | tiered v1 (`apply_patch_tiered.py`, not published as a patch file) | `results/session2_tier.md` |
| checks A, B, C | patch v1, tiered v1 and v2 | `results/session2_tier.md` |
| repeat timing run | v2 cells, plus one v1 cell (pruned file, head on) to carry the pruned speed over | `results/session2_tier.md` |

### Guards in patch v2 (from `apply_patch_tiered2.py`; SOURCE-READ = read in source code, nothing run)

The guarded uses below fail safe instead of silently giving wrong tokens. One known path is not guarded: training (see the untested cases). The computation of supported uses is meant to be unchanged (check B below).
- **G1. Backend sampling** (`-bs`, `"backend_sampling": true`): the context refuses a backend sampler while the pruned or tiered head is in use. It warns once and samples on the CPU from the full-vocabulary logits instead, as b13024 already does for `SPLIT_MODE_TENSOR`. Without G1 the backend sampler would read the head output directly and return a row index, not a token id.
- **G2. LoRA:** an assert stops the program if an adapter has a tensor for `output` while the pruned or tiered head is in use (the adapter would otherwise be ignored). In `llama-server`, which accepts a per-request `lora` field, a request that turns on an adapter with an `output` tensor would therefore stop the whole server process; this needs an operator who loaded such an adapter (SOURCE-READ in an independent review, not run).
- **G3. encode():** an assert that the pruned or tiered head is not in use (encoder graphs copy logits without the spreading step).
- **G4. Memory:** the host-side copy goes one output row at a time through a one-row buffer (at most n_vocab floats, 608 KB). v1 used a per-thread buffer of n_outputs x rows that never shrank (134 MB after one 512-row batch).
- **G5.** The head output is asserted contiguous before the row-wise copy.

Checks of patch v2 (MEASURED, details in `results/session2_tier.md`; rules written before the runs; reference = a build of the unmodified b13024 source with the same MSVC compiler and flags):
- A: patch v1 with the head path off gives a base logits file (`llama-perplexity`, 12,288-token text) byte-identical to the unmodified build, on the original file and on a pruned file with `LLAMA_PRUNED_HEAD=0`, and the same greedy text (128 tokens) on 3 prompts. So the patch itself changes no number when the head is off.
- B: with the head on, v2 gives byte-identical logits to patch v1 on the pruned file and to tiered v1 on the tiered file, and to the unmodified build on the original file.
- C: with `-ub 128 -b 512`, the head-off logits are byte-identical to the unmodified build, and the tiered head's KL against the full head is the same as at `-ub 512` (0.004191, same top token 99.493%).
Timing of v2: see `results/session2_tier.md` (repeat run).

### What was checked for patch v1

With the head on, the kept logits matched the full head in one setting (same program, `llama-perplexity`, 8 threads, batch 512, one sequence; `results/session2_prune.md`, online check). With the head off (`LLAMA_PRUNED_HEAD=0`), no difference in speed was seen against the official build, within 4 percent (61.86 against 61.84 tokens/s, 95% interval -4.1 to +4.1%).

### Untested cases (both patches unless a check above says otherwise)

- other thread counts (8 in the online check, 4 in the timing runs);
- `-ub` smaller than `-b` other than `-ub 128 -b 512` with 8 threads (check C, v2, tiered file);
- prompts longer than 512 tokens;
- sampled output;
- logit bias (in a pruned file, dropped tokens have logit minus infinity; a bias cannot raise them);
- grammar-constrained sampling;
- a LoRA adapter on the output head (v2 stops with an assert, G2);
- backend sampling (v1: wrong tokens; v2: refused and replaced by CPU sampling, G1, not run);
- training through `llama_opt_epoch` (used by `examples/training/finetune.cpp`): not guarded. It builds its labels at the width of the head output with a one at the token id; with the tiered head the rows are in kept-then-tail order, so the labels would be silently wrong, and with the pruned head ids below 65,536 get wrong labels and the first id at or above 65,536 stops on an assert (SOURCE-READ in an independent review, not run; nobody here trains);
- embeddings;
- `--no-mmap` or `--mlock` (both heads, 191 MB and 82.6 MB, are then resident in memory, and with a tiered file also the 43.55 MB tail);
- more than one slot with the logits compared.

Other behaviour (SOURCE-READ): the pruned or tiered head is on whenever the model file has the `pruned_head.ids` metadata, unless the environment variable `LLAMA_PRUNED_HEAD` switches it off. Both patches read it as `!(e && atoi(e) == 0)`: only an unset variable or a value that reads as a non-zero number, such as `1`, leaves the head on; any other value, including `0`, `true` and an empty value, switches it off. Patch v2 prints the state at load ("in use" or "off (LLAMA_PRUNED_HEAD=0)"), so a run's log shows which state it had.

### Build notes

- Every build command published here configures with `-DLLAMA_USE_PREBUILT_UI=OFF`. Reason: b13024's default (ON) downloads a prebuilt web UI from Hugging Face at build time. This happened in the session2 builds before 02:52 (pruned, tiered and the sparse up op build) and was not approved; the web UI was never served (the server runs used `--no-webui`).
- The patched builds are MSVC builds (`exp_prune/build_pruned.ps1`); the official b13024 release used as a reference is a different compiler build (`results/build_info.md`). Compare answers only within one build.
- On the test PC the user-level environment variable `LLAMA_ARG_SPEC_TYPE=ngram-simple` was set (it predates the project). `llama-server` reads it: n-gram self-speculation, which shows as "draft acceptance" lines in its log. `llama-bench`, `llama-completion` and `llama-perplexity` do not read it. It was set during all of the main project's 30-question runs, including the pruned-head run. Clear it, or set it on purpose, when you compare server results. What it does to server speed and to the greedy text was measured later: `results/session2_speculation.md`.

## Third-party data and licences (summary; details and attribution lines in `results/session2_sources.md`)

Only token ids derived from these sources are in this package, never their text or code. Token-count tables are withheld until the owner decides (they are the closest thing to the NC and SA licensed chat data). Nothing downloaded was executed.
- Kept lists v1 and v2 (`results/raw/session2_prune/keep_*.txt`, `keep2_*.txt`): from Stanford Alpaca (CC BY-NC 4.0), Databricks Dolly 15k (CC BY-SA 3.0), the GSM8K train split (MIT), the Python standard library and the llama.cpp b13024 sources.
- Extra, list v3 without AutoMapper (`results/raw/session2_keep3_noautomapper/`): adds 15 public code repositories (MIT, Apache-2.0 or dual) and the Leipzig news corpora; no GSM8K.
- **Leipzig Corpora Collection:** terms page https://wortschatz.uni-leipzig.de/en/usage . The downloadable corpora are CC BY: on 2026-12-07 the session that maintains this repository read the terms page in a browser (nothing was downloaded or accepted; the page showed no gate). It says: "The data and applications provided by the project are protected by copyright. They are made available free of charge for private and scientific use under the Creative Commons licence CC BY-NC." and "The text corpora offered for download are made available under the Creative Commons licence CC BY." We rely on the second, more specific sentence. Only ids are published; counts are withheld; no text. Attribution lines:
  - Leipzig Corpora Collection (2024): English news corpus based on material from 2024, 100K sentences (eng_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/eng_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): French news corpus based on material from 2024, 100K sentences (fra_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/fra_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Spanish news corpus based on material from 2024, 100K sentences (spa_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/spa_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): German news corpus based on material from 2024, 100K sentences (deu_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/deu_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Italian news corpus based on material from 2024, 100K sentences (ita_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/ita_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Portuguese news corpus based on material from 2024, 100K sentences (por_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/por_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Dutch news corpus based on material from 2024, 100K sentences (nld_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/nld_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Polish news corpus based on material from 2024, 100K sentences (pol_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/pol_news_2024_100K.tar.gz
  - Leipzig Corpora Collection (2024): Turkish news corpus based on material from 2024, 100K sentences (tur_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/tur_news_2024_100K.tar.gz
- **The kept list inside the tested tiered file is list v3, `keep3_65536`, and it is not published** (MEASURED from the file's `pruned_head.ids` metadata: identical set). It shares 48,900 of 65,536 ids with list v2, the list inside the pruned file, so the two files keep different tokens. The AutoMapper-free extra `keep3noAM_65536` shares 65,255 ids with it and is not the tested list.
- **AutoMapper:** no ids, counts or text derived from it are published (its licence, the Reciprocal Public License 1.5 or a commercial licence with access terms, is unclear for this use). The measurements of the tiered file, whose list was counted with AutoMapper included, are published (`results/session2_tier.md`, `results/raw/session2_tier/`).
- Withheld: every token-count table (`counts.json` of the v1/v2 lists, `counts3_noAutoMapper.json` of the v3 extra) until the owner decides, and the files derived with AutoMapper listed in `results/session2_sources.md` (`keep3_*.txt`, `tier_keep3_*.txt`, `counts3.json`).
