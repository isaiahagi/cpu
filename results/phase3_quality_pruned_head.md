### Phase 3: what the pruned and tiered output heads do to answers (measured, 30 questions per test)

SmallThinker-4B-A0.6B picks each next word with an output head of 152,000 rows (191 MB read per token). The research session built two files that shrink it. The **pruned head** keeps 65,536 of the rows byte for byte and gives every other token a score of minus infinity, so a dropped token can never be written. It ran at 73.7 tokens/s against 61.8 for the original in the same run (+19.2 percent, clear) and at 75.7 against 62.0 in a second run ([speed](session2_prune.md), [real text](session2_gap.md)). The **tiered head** keeps 65,536 rows exactly (a different list from the pruned head's, list v3, which is not published yet because the licence of one of its sources is unclear) and stores all the other rows in 2 bits (Q2_K), so no token becomes impossible. It ran at 67.9 tokens/s against 62.7 for the original in the same run (+8.2 percent, clear; [results](session2_tier.md)).

Here are the same question sets as in paper 2: the first 30 questions of GSM8K (math), HumanEval (code) and IFEval (instruction following), greedy answers, thinking mode off, 6 requests at once, `benchmarks/quality/run_eval.py`. The pruned and tiered files need a patched llama-server (a Windows MSVC build of llama.cpp b13024). The pruned rows used the patch `llama-b13024-pruned-head.patch`; the tiered row used the first tiered build, which is not published as a patch file (the published `llama-b13024-pruned-tiered-head-v2.patch` gives byte-identical logits with the head on; both are in [patches](../patches)). Every other row was answered by the official llama-server. Cells are questions answered correctly out of 30.

| Run | Server program | Math | Code | Instructions |
|---|---|---|---|---|
| original file, Q6_K head | official | 23 | 30 | 25 |
| original file, repeat (same program, same flags) | official | 23 | 30 | 25 |
| original file, flash attention off | official | 22 | 30 | 21 |
| Q5_K head | official | 21 | 30 | 25 |
| Q4_K head | official | 19 | 30 | 23 |
| pruned file, head switched off (`LLAMA_PRUNED_HEAD=0`, the control) | patched | 21 | 30 | 24 |
| pruned file, head on, run 1 | patched | 20 | 29 | 22 |
| pruned file, head on, run 2 (`LLAMA_PRUNED_HEAD=1` recorded) | patched | 20 | 29 | 22 |
| tiered file, head on (`LLAMA_PRUNED_HEAD=1` recorded) | patched (tiered build, first version of the patch) | 22 | 30 | 22 |

**Question by question** (`benchmarks/phase3/diff_answers.py`). "Identical" counts answer texts that are the same character for character (math / code / instructions, of 30 each). "Worse" and "better" count questions that went from right to wrong and from wrong to right. p is the exact two-sided sign test on those two counts; these comparisons were chosen after seeing the data and are not corrected for their number.

Every run against the first original run:

| Run | Identical text | Worse | Better | p |
|---|---|---|---|---|
| original, repeat | 24 / 30 / 27 | 1 | 1 | 1.00 |
| original, flash attention off | 11 / 23 / 6 | 6 | 1 | 0.125 |
| Q5_K head | 6 / 26 / 8 | 4 | 2 | 0.69 |
| Q4_K head | 3 / 20 / 3 | 9 | 3 | 0.146 |
| pruned file, head off (control) | 12 / 29 / 6 | 5 | 2 | 0.45 |
| pruned file, head on, run 1 | 12 / 27 / 6 | 8 | 1 | 0.039 |
| pruned file, head on, run 2 | 11 / 26 / 6 | 7 | 0 | 0.016 |
| tiered file | 8 / 27 / 6 | 6 | 2 | 0.29 |

The heads against the head-off control (the pruned file on the patched server with the pruned path switched off; for the first two rows it is the same file and the same program, only the head differs):

| Comparison | Identical text | Worse | Better | p |
|---|---|---|---|---|
| pruned head on, run 1, against head off | 26 / 28 / 17 | 4 | 0 | 0.125 |
| pruned head on, run 2, against head off | 23 / 27 / 17 | 4 | 0 | 0.125 |
| pruned head on, run 1, against pruned head on, run 2 | 20 / 27 / 24 | 1 | 1 | 1.00 |
| tiered file (another patched build) against head off | 16 / 28 / 10 | 2 | 1 | 1.00 |

**What this shows and what it does not.**
- **The scores alone cannot separate the head from noise.** Thirty questions per test are few: the 95 percent interval of 23 of 30 is 59 to 88 percent. The original scored 23, 30, 25 twice and still wrote different text for 9 of 90 answers. Turning flash attention off, a change that should not matter, changed 19 of 30 math and 24 of 30 instruction answers and lost 6 questions while winning 1.
- **A different server program moves the answers as much as the pruned head does.** The same pruned file with the pruned path switched off, on the patched MSVC server, wrote the same text as the original for only 12 / 29 / 6 of 30 answers (head on: 12 / 27 / 6 and 11 / 26 / 6) and scored 21, 30, 24 against 20, 29, 22. The research session found the same on one prompt: the official Clang release and the MSVC builds give different greedy text from character 69 on. Compared with the original, the pruned runs lose 8 and 7 questions and win 1 and 0; the control alone loses 5 and wins 2.
- **Two questions look like real losses.** HumanEval 17 and IFEval 25 are right in the original, in its repeat and in the head-off control, and wrong in both head-on runs; no question goes the other way. They are also right with flash attention off and with the Q5_K and Q4_K heads. We picked them after seeing the data, so this is a lead, not a test. In HumanEval 17 the function name came out as `parse_musics` instead of `parse_music`: the token `_music` is in the vocabulary and is not in the kept list. In IFEval 25 (write in capital letters only) the original, its repeat, the control, the Q5_K and Q4_K heads and both pruned runs loop until they hit the 1280-token limit (flash attention off and the tiered head stop after 263 and 408 tokens). The original, its repeat and the control have no lowercase letter and pass, while the pruned answers wrote `WASn't` twice, 4 lowercase letters, and fail. The three tokens involved (` WAS`, `n`, `'t`) are all in the list, so we did not find which dropped token, if any, started the difference.
- **Instruction answers do move with the head.** The two head-on runs wrote the same text for 24 of 30 instruction answers, but only 17 of 30 match the head-off control. For math (20 of 30 between the two head-on runs, 26 and 23 against the control) and code (27, 28 and 27) there is no such pattern.
- **A visible example outside the scores:** IFEval 0 asks for some words in all capital letters. The original answer has "100% RENEWABLE ENERGY" and both pruned answers have "100% RENWABLE POWER" (both still pass that question). The token ` ENERGY` is in the vocabulary and not in the list, which fits `POWER`; we did not find which dropped token caused the misspelling. Only 51 percent of the all-capital word tokens are in the list.
- **The tiered head did not lose those two questions.** With a 2-bit tail instead of dropped rows and a different kept list (v3, which covers capital letters, code names and other languages better than the pruned head's list v2; 48,900 of the 65,536 ids are shared), HumanEval 17 and IFEval 25 are right, and the file scored 22, 30, 22. For HumanEval 17 the difference can be read off the lists: `_music` is in neither list, so only a head that still scores the dropped rows (the 2-bit tail) can write it. Against the head-off control the tiered file lost 2 questions (IFEval 17 and 22) and won 1 (math 12), no more than the differences between the other runs. IFEval 17, 22, 26 and 27 are also lost in runs that have nothing to do with the pruned head (with flash attention off all four are lost), so they flip with small changes and cannot be assigned to the head. This is one run: no repeat, and no control of the tiered program with its own head off (the reference is the pruned program with the head off). It ran on the first version of the patch; the research session checked that the second version, the one published, gives byte-identical logits with the head on, so the answers carry over as logits, not as re-run questions.
- **Copying code and JSON is where the cost shows (found after these runs).** The research session's speculation test ([results](session2_speculation.md)) used four copy prompts: a Python code rewrite, a Python refactor, a Luau script edit and a JSON edit. With the head on, all four answers were wrong in ways the head-off answers were not (one prompt per type, 3 requests per cell, found by a check made after the runs):
  - Python rewrite: the dictionary keys `"quantity"` and `"discount"` became `"Quantity"` and `"Discount"` (a KeyError). The requested rename was skipped, but the official answer skipped it too.
  - Python refactor: `monthly_payout`, and the second function was dropped.
  - Luau edit: `FindFirstChild("Coin")` for `FindFirstChild("Coins")`, and several more breaks (a call to `Players:FindPlayerFromCharacter`, which is not a Roblox API, spaces for tabs, the cleanup handler dropped).
  - JSON edit: all 6 answers renamed seven keys (`max_players` became `max_users`, `difficulty` became `diff`) and invented one.
  - The pruned file's kept list misses 10.3 percent of the Luau prompt's tokens, 3.4 percent of the JSON's and 1.2 to 1.6 percent of the Python prompts'. The 30-question tests did not show this, probably because their questions rarely copy identifiers (a guess).
- **What measures the head better than these tests** is the answer-shift test on the 6,120 scored positions of one common text: the pruned head keeps the top token at 99.69 percent of them (99.81 percent over all 12,288 positions of that text, counted offline). On chat answers, counted offline, it keeps the top token at 99.52 percent of positions (99.4997 percent without one stray extra answer in that set). But all of the 40 most likely tokens are kept only 84 percent (text) and 60 percent (chat) of the time ([results](session2_prune.md)).
- The kept list came from four sources (Alpaca and Dolly instructions, the GSM8K training questions, Python standard-library source and llama.cpp source), none of them text of the three test sets (the tests use the GSM8K test split). It was revised once after looking at the misses of its first version on the research session's own chat answers. The questions of these three tests must not be used to build the next version.
- **Setup limits.** The server ran with n-gram self-speculation switched on by a Windows user setting on the test PC, in every run of this page (see [How we measure](../docs/HOW_WE_MEASURE.md)). In these runs 15 to 26 percent of the tokens written came from accepted drafts (`results/raw/quality_draft_counts.json`). The patched server is a different compiler's build of the patched source; with the pruned path switched off it gives byte-identical logits to a build of the unmodified source with the same compiler (the research session's check, [results](session2_tier.md)). Greedy answers only. One model, one file per row, 30 questions per test.

Raw answers: `results/raw/quality_<run>_<task>.jsonl` with the run names `smallthinker-prune65k` (head on, run 1), `smallthinker-prune65k-headoff`, `smallthinker-prune65k-headon2` and `smallthinker-tier65k`; the other rows are in [phase3_quality_heads.md](phase3_quality_heads.md) and paper 2. Each `quality_<run>_meta.json` holds the command and, for the last three runs, the `LLAMA_` variables.
