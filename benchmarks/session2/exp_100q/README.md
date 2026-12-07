# exp_100q: 100 tokens/s in ONE request on a Qwen model (2026-12-07)

Probe (exploratory): `spec_probe.py`. Qwen3-4B reached 51 at most on edits; Qwen2.5-Coder-1.5B passed 100; Q4_0
requantisation of Qwen3-4B made batches slower and was dropped.

## Confirm (rules written before its data): `confirm.py`
- Models: Qwen2.5-Coder 1.5B and 3B, the local Ollama files, run with the official llama.cpp b13024 `llama-server`,
  CPU only, `-t 4 -tb 8 -np 1`.
- 6 edit tasks on 3 whole source files of this project (not the probe's cut-down file). Each task asks for one small
  change and the complete file back. Greedy, `cache_prompt false`.
- Settings: `none` (1 block) and `ngram-simple` size-n 8, size-m 128 (3 blocks), task order random (seed 101).
- A task is **correct** only if the code block equals the expected file, ignoring trailing spaces and blank lines at the ends.
- A task **reaches 100** only if every one of its 3 speculation runs is at least 100.0 tokens/s (`predicted_per_second`).
- Wrong outputs are reported next to their speed and are never counted as a success.
- This is edit work, where the answer mostly repeats the input. It says nothing about ordinary chat, which does not speed up.

## Notes added when published
- `inputs/` holds the three files the tasks edit. `confirm.py` reads them from `../exp_100` and `../exp_s3`; copy them there to rerun.
- `run_eval_local.py` is `benchmarks/quality/run_eval.py` with only its paths changed.
- Server logs and run metadata are not published (local paths). The error text of the code answers was removed for the same reason.
