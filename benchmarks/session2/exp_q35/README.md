# Experiment: Qwen3.5 past 60 tokens/s in a real chat (pruned output head + MTP self-speculation)

Status: rules for the formal runs written 2026-12-10 about 09:50 local, AFTER the pilot runs listed below and BEFORE any formal data.

## Question
The owner asked for a Qwen model that writes at least 60 to 70 tokens/s in one real chat on this PC (Ryzen 7 5700G, 16 GB DDR4-3200, CPU only), and for the path to 100+ tokens/s on a smart model.

## Models (downloaded 2026-12-10, hashes in models/qwen35_mtp/SOURCES.txt)
unsloth/Qwen3.5-{0.8B,2B,4B}-MTP-GGUF, Q4_0. These files keep Qwen3.5's own multi-token-prediction (MTP) layer, which llama.cpp b13024 can use as a draft (`--spec-type draft-mtp`).

Bytes read per generated token (MEASURED from the file headers with a stdlib reader; the output head is tied to the token embedding, Q6_K):

| model | layers (trunk) | output head | head share |
|---|---|---|---|
| Qwen3.5-0.8B | 289.3 MB | 208.6 MB | 42% |
| Qwen3.5-2B | 790.2 MB | 417.2 MB | 35% |
| Qwen3.5-4B | 2062.3 MB | 521.5 MB | 20% |

The head is the largest single cost of the small Qwen3.5 models, because their vocabulary has 248,320 tokens.

## Levers
1. **Pruned output head** (session2 lever, first built for SmallThinker in exp_prune): keep N of the 248,320 head rows, copied byte for byte. Every kept token's logit is bit-identical to the full head; dropped tokens get -inf and can never be written. Program: `session2/build/prunedq` = b13024 + `exp_prune/apply_patch.py` + `exp_q35/apply_patch_q35.py` (Qwen3.5 main head) + `exp_q35/apply_patch_q35_mtp.py` (patch v2: the MTP draft head uses the pruned head too). `LLAMA_PRUNED_HEAD=0` restores the full head.
   Kept lists: the exp_list3 v3 recipe unchanged (`build_keep_q35.py`), same 19 corpora, Qwen3.5 tokenizer: 65,536 / 98,304 / 121,929 rows (121,929 = forced classes + every token seen in any corpus, the analogue of SmallThinker's near-lossless 91,498 list). Files: `session2/models_q35/q{08,2B,4B}-p<N>.gguf`, made by `gguf_add_pruned_head_q35.py` (byte checks pass).
2. **MTP self-speculation**: Qwen3.5's own MTP layer drafts 1 to 3 tokens, the full model checks them in one batch. With greedy decoding the accepted text is the model's own greedy text (lossless up to batch-vs-single rounding).
   Bug found in the pilot and fixed: llama-server samples the draft on the backend by default (`--spec-draft-backend-sampling`), which read the pruned head's row numbers as token ids (acceptance fell from 67% to 35%). With a pruned MTP head every MTP config passes `--no-spec-draft-backend-sampling`.

## Pilot runs (2026-12-10 09:20 to 09:45; one launch each, NOT the result; they chose the thread counts and the formal cells)
llama-bench tg128, 3 repeats, 4 threads: 0.8B stock 56.2, pruned 65,536 73.9, 98,304 70.1, 121,929 66.0; 2B stock 25.8, p65 32.7; 4B stock 11.9, p65 13.3. Best threads: 4 for the 0.8B (5 within 1%), 4 to 5 for 2B and 4B.
Chats (one prompt, 256 to 400 tokens, server timing, 5 threads unless noted): 0.8B stock plain 50.9 (4 threads); p65 plain 66.0; p65 + MTP 1 draft 69.0; p122 plain 59.3 (4 threads); 4B stock 11.8, stock + MTP 3 drafts 13.9 (n-max 2), p65 + MTP 3 drafts 21.4; 2B stock 24.3, p65 + MTP 3 drafts 37.7.
Greedy smoke test: the 0.8B 98,304-row file wrote byte-identical text with the head on and off (160 tokens, code prompt).

## Formal run T1: llama-bench blocked A/B (`spec_q35.json`, runner `speed_ab_s2.py`, same rules as every project speed test)
4 threads, tg128, 3 repeats per launch, 5 blocks, random order per block, warm-up per (program, model). Cells: 0.8B stock (official program), 0.8B same program + pruned file with the head OFF (control: the patch and the extra tensor cost nothing), 0.8B p65 / p98 / p122, 2B stock / p65, 4B stock / p65. "Clear" = Welch 95% interval of the difference excludes zero AND launch ranges do not overlap.
CALCULATED expectations (pilot-scaled): 0.8B p65 about +30%, p122 about +17%; 2B p65 about +27%; 4B p65 about +12%.

## Formal run T2: real chats (`chat_cfg.json`, runner `chat_bench.py`)
llama-server, one slot, 5 threads, greedy, max 256 new tokens, thinking off, 8 fixed prompts (`prompts_chat.txt`, written before the run: code, explanation, arithmetic word problem, email, list, table, Spanish, JSON) for the 0.8B configs, the first 4 of them for the 4B configs. 3 rounds, config order shuffled per round (seed 20261210). Speed = the server's own `timings.predicted_per_second` for that reply. `LLAMA_ARG_SPEC_TYPE` (n-gram self-speculation, set on this PC) is removed from the server's environment, so "plain" is plain.
Configs: 08_stock, 08_p65, 08_p65_mtp1, 08_p122, 08_p122_mtp1, 4b_stock, 4b_stock_mtp3, 4b_p65_mtp3.

**Rule G (the owner's goal), written before data:** a config "passes 60 in a real chat" if the mean over all its replies is >= 60.0 tokens/s AND each round's mean is >= 60.0. The per-reply minimum and the share of replies >= 60 are reported with it. A pass with a pruned head is always reported together with its quality cost (below), never alone.
**Rule L (lossless check):** an MTP config's replies are compared with the plain replies of the same file; count identical replies. Any difference is reported with its first differing position.
Speedups between configs: mean of per-prompt ratios (same prompt, same round), with the range.

## Quality (after the timing runs, lock held, not timed)
- Q1 same top on the project's KL text (`kld_q35.py`, 12 chunks x 512 = 6,144 positions; base = the same program and file with the head OFF): "same top" = the share of positions where the full model's top token is kept. KL is infinite by construction (dropped tokens) and not reported. Control: the official program on the stock file against the same base.
- Q2 chat top-1 coverage: share of the stock 0.8B's greedy chat tokens (T2 replies, re-tokenized) that are in each kept list.
- Q3 30-question tests (`exp_100q/run_eval_local.py`, 30 GSM8K + 30 HumanEval + 30 IFEval, no thinking, the paper 2 method; the eval server inherits this PC's n-gram speculation exactly as in paper 2): 0.8B stock, p65, p122; 4B stock, p65.
- **Rule Q (written before data):** a pruned list is "free" only if same top >= 99.9% (Q1) AND its 30-question total is within 2 points of stock; "usable with a stated cost" if same top >= 99.5%; otherwise it is reported as "fast but changes answers", with the score.

## Results (MEASURED; added after the runs, nothing above changed)

### T1 llama-bench (run q3520261210T093944, `report_q35.md`)
Means of 5 launches: 0.8B stock 52.0, head off 55.8 (+7.3%, not clear), p65 70.0 (+34.6%, clear), p98 65.7 (+26.2%, not clear), p122 62.9 (+20.9%, not clear); 2B 26.2 to 32.7 (+24.6%, clear); 4B 11.6 to 13.5 (+16.4%, not clear: interval excludes zero, ranges overlap). Noisy run: launches 9, 10, 11, 28 and 34 began with the machine 41 to 59% busy (the first block began while I was still making tool calls; my mistake).

### T2 chats (run chat20261210T095751, `chat_summary_chat20261210T095751.md`)
| config | mean tok/s | round means | min to max | rule G |
|---|---|---|---|---|
| 08_stock | 51.0 | 50.8, 51.1, 51.1 | 49.7 to 51.8 | no |
| 08_p122 | 60.5 | 60.6, 60.4, 60.6 | 59.9 to 61.2 | PASS |
| 08_p122_mtp1 | 64.5 | 65.7, 65.7, 62.2 | 53.5 to 76.2 | PASS |
| 08_p65 | 65.7 | 66.7, 66.4, 64.0 | 61.3 to 67.5 | PASS |
| 08_p65_mtp1 | 71.5 | 70.1, 71.9, 72.4 | 59.4 to 81.7 | PASS |
| 4b_stock | 12.1 | | 11.8 to 12.2 | |
| 4b_stock_mtp3 | 18.3 | | 15.2 to 21.1 | |
| 4b_p65_mtp3 | 22.8 | | 19.0 to 25.7 | |
Rule L fails: MTP replies matched the same file's plain replies in 9/24 (p65), 3/24 (p122) and 3/12 (4B stock). First differences 19 to 620 characters in.

### Quality
- Q1 same top (`kld_q35.jsonl`, base = same program head off): 0.8B official-program control 98.203%, self control 100.000%, p65 96.732%, p98 99.575%, p122 99.967%; 4B official control 98.268%, p65 95.915%. Rule Q first half: p122 >= 99.9% (candidate for "free"), p98 "usable with a stated cost", p65 "fast but changes answers".
- Q2 chat coverage (`cover_chat_result.txt`): stock 0.8B chat tokens kept 94.90% (p65), 99.01% (p98), 100% (p122); 4B 95.92% / 98.53% / 100%.
- Text controls (`chat_ctrl_runs.jsonl`, one round, same program head off as reference): 0.8B p122 8/8 identical, p65 2/8, our build vs official 1/8; 4B p65 0/4, build 1/4, MTP3 on the p65 file 1/4.
- Q3 30-question tests: see the next note.

### Notes and corrections
- Quality queues 1 and 2 (10:18 to 10:27) were stopped: the KL step could not start its program (a relative path with forward slashes), and IFEval scoring needs `absl`, which is in the project's main `.venv` (the one paper 2 used), not the session2 venv. Queue 3 reran them; the eval harness resumed from finished items. The failed KL records are kept in `kld_q35_failed_launch_1018.jsonl`.
- The exact timed kept lists (`keep3_*.txt`, `counts3.json`) are withheld: one corpus (AutoMapper, C#) has unclear licence terms. Published: the AutoMapper-free lists in `noam/` (246 / 266 / 191 ids differ, `build_keep_q35.py noam`).
- Patch v3 (arch qwen2, for exp_targets) was added to the same source tree after these runs and built into `build/prunedq3`; the qwen35 code and the `build/prunedq` binaries used here are unchanged.

## Follow-up (rule written 2026-12-10 about 12:25, after the 30-question results, before its data)
The 30-question tests: 0.8B official 40/90, head off 43, p122 45, p65 22 (31 answers hit the length limit), p65 + MTP 26; 4B official 80, 4B p65 63 (code 28 to 12). So the 65,536-row head breaks answers, and the 4B's 22.8 rests on it. Follow-up run `chat_4b_p122.json` (same protocol as T2, 3 rounds, 4 prompts): 4B stock, stock + MTP 3, p122, p122 + MTP 3, and head off + MTP 3 (same program and file: separates the head from the build). Then a 30-question test of the 4B p122. The paper's 4B headline becomes the fastest 4B setting whose head is p122 or none; rule G does not apply (the 4B was never expected to pass 60).

- Correction (12:50, from the claims review): the KL text check scores the second half of each 512-token chunk, so "12 chunks x 512 = 6,144 positions" above is about 3,060 scored positions. Rule Q says "within 2 points of stock"; the p122 total (45) is 2 above the head-off control and 5 above the official program, which the rule did not foresee; the paper reports it as no measured loss, not as "free".
