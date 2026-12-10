<div align="center">
  <h1>cpu</h1>
  <p><strong>fast local intelligence. no graphics card required.</strong></p>
  <p>open research into high-speed, cpu-only language model inference.</p>
  <img alt="Research phase 3" src="https://img.shields.io/badge/research-phase%203-blue?style=flat-square">
  <img alt="CPU only" src="https://img.shields.io/badge/inference-CPU%20only-555555?style=flat-square">
  <img alt="One real chat at 101.9 tokens per second: Qwen2.5-0.5B-Instruct with a trimmed output head (paper 8)" src="https://img.shields.io/badge/one%20chat-101.9%20tok%2Fs%20%28Qwen2.5--0.5B%29-238636?style=flat-square">
  <img alt="Qwen3.5-0.8B at 64.5 tokens per second in a real chat, trimmed head and its own draft layer (paper 7)" src="https://img.shields.io/badge/Qwen3.5--0.8B-64.5%20tok%2Fs-238636?style=flat-square">
  <img alt="SmallThinker-4B-A0.6B unmodified at 64 tokens per second, empty chat" src="https://img.shields.io/badge/SmallThinker%20plain-64%20tok%2Fs-238636?style=flat-square">
  <img alt="gpt-oss-20b runs on the CPU at 12.8 tokens per second with its draft model (paper 9)" src="https://img.shields.io/badge/gpt--oss--20b%20on%20CPU-12.8%20tok%2Fs-1f6feb?style=flat-square">
  <img alt="Up to 139 tokens per second when the answer reproduces its prompt, with n-gram speculation" src="https://img.shields.io/badge/copy--heavy%20answers-up%20to%20139%20tok%2Fs-d29922?style=flat-square">
  <img alt="Nine papers" src="https://img.shields.io/badge/papers-9-555555?style=flat-square">
  <img alt="Measured and calculated numbers are labelled" src="https://img.shields.io/badge/numbers-labelled-8957e5?style=flat-square">
  <p><a href="#research">research</a> · <a href="#results-so-far">results</a> · <a href="#benchmarks">benchmarks</a> · <a href="#hardware">hardware</a> · <a href="#reproduce">reproduce</a> · <a href="#roadmap">roadmap</a></p>
</div><hr>

## research

`cpu` is an independent research project about how fast a capable language model can write text on an ordinary computer processor, with no graphics card.

Our target is a sustained **40–50+ tokens per second** from models with 2–4 GB of weights, without a noticeable loss in reasoning, coding or instruction following.

**Where we are (2026-12-10).** The unmodified model (SmallThinker-4B-A0.6B) writes about 64 tokens/s with an empty chat. Changes to its output head reach 66 to 76 tokens/s, at a cost that ranges from a small shift of the answers (tiered head, +8%) to miswritten identifiers when copying text (pruned head, +20%). N-gram speculation in `llama-server` reaches 112 to 139 tokens/s of writing speed on answers that reproduce or quote their prompt; answers that copy less gain less, and free text is not faster. With the same method, Qwen2.5-Coder-1.5B wrote 110 to 145 tokens/s on four of six code-edit tasks (77 to 92 counting the time to read the file), but got only one of the six edits exactly right ([paper 6](papers/06-qwen-coder-edit-speculation.md)). **A Qwen model now passes 60 tokens/s in a real chat:** Qwen3.5-0.8B wrote 60.5 tokens/s with an output head trimmed to the 121,929 tokens our texts use (51.0 with the official program; the same text as the untrimmed head in the same program in all eight test chats), 64.5 with its own draft layer (MTP); a harder trim reached 71.5 but broke the answers (22 of 90 questions against about 40). MTP made the smarter Qwen3.5-4B 1.5 to 1.6 times as fast (12.1 to 18.3 tokens/s) ([paper 7](papers/07-qwen35-past-60-in-a-real-chat.md)). **One model now passes 100 tokens/s in one ordinary chat:** Qwen2.5-0.5B-Instruct with the same kind of trimmed head wrote 101.9 tokens/s on average over 24 real chat replies (every reply at least 100.1; 86.8 with the official program), with the same 30-question score as the untrimmed model in the same program; it is a small model (31 of 90 questions) ([paper 8](papers/08-100-tokens-per-second-in-one-chat.md)). Of four bigger models we were asked to push, gpt-oss-20b runs at 11.6 tokens/s (12.8 with its draft model), Gemma 4 12B at 5.2 (13.2 with its draft model), Qwen4-35B-A3B at 11.1 (11.9 with fewer experts and its draft layer), and DeepSeek-R1-Distill-Qwen-1.5B at 36.4 in one chat (39.1 with a trimmed head) ([paper 9](papers/09-four-big-asks-on-one-small-pc.md)). The total of many requests at once also passes 100: 106 to 111 tokens/s with 8 and about 150 with 16, at 10 to 15 tokens/s each ([how, and what did not get there](docs/REACHING_100.md)). The results below say what each number rests on, and [docs/SPEED_LEVERS.md](docs/SPEED_LEVERS.md) puts every lever next to its cost.

We measure first and optimize second. Every measured number in this repository comes with the command that produced it, the raw data and the conditions it was measured under, with some exceptions, noted in [docs/HOW_WE_MEASURE.md](docs/HOW_WE_MEASURE.md) and on the result pages. A number that was calculated and not measured is labelled as calculated.

We look at memory bandwidth, mixture-of-experts models, sparse activation, ternary weights, CPU kernels and speculative decoding.

**New track: training on a CPU.** Open models should be open to change as well as to run, whatever hardware you have. We have started asking what it takes to train a tiny model from scratch and to fine-tune open models with no graphics card. So far this is reading and arithmetic only: we have not trained anything yet. Start with [Training and fine-tuning on a plain CPU](docs/TRAINING_ON_CPU.md).

## results so far

1. **Memory speed is the limit, not the processor's math.** This PC reads memory at about 41.7 GB/s at best. A model can write at most that number divided by the bytes it reads for each token. In paper 2 real speeds were about 60 to 75 percent of that ceiling; on a quiet PC in Phase 3 seven dense 4-bit models reached 71 to 100 percent of a 41 GB/s ceiling (calculated from speed times file size, [table](docs/MODEL_SURVEY.md)). ([paper 1](papers/01-memory-bandwidth-limits.md), [paper 2](papers/02-eight-model-benchmark.md), [paper 3](papers/03-context-slowdown-profiling.md))
2. **The fastest model we found is SmallThinker-4B-A0.6B at about 64 tokens/s** with an empty chat (62.8, 63.3 and 64.5 in three runs on a quiet PC with 4 threads, 63.7 on average over their 12 launches, or 63.6 without one launch that began with the machine 41% busy; paper 2 measured 61, when the machine load was not recorded). It is a mixture-of-experts model: it holds 4B weights but reads only about 0.6B of them per token. ([paper 2](papers/02-eight-model-benchmark.md), [thread test](results/phase3_st_threads.md))
3. **Long chats slow it down.** At 2048 tokens of chat it writes about 38–40 tokens/s, and about 18–19 at 8192. The slow part is the attention step, which reads memory at about 7 GB/s while the weight steps read at 36–38 GB/s. ([paper 3](papers/03-context-slowdown-profiling.md))
4. **Turning flash attention off speeds up long chats**: +20% at 2048 tokens and +56% at 8192 (interval +34% to +79%, and the default setting ran at two different speeds at 8192), and 7% slower with an empty chat. ([paper 4](papers/04-flash-attention-off-speedup.md)) It moves the model's answers a little more than a change of thread count does (mean KL divergence 0.0053 against 0.0045 to 0.0046 for the thread-count controls; at the edge of the noise level, because the verdict depends on how the limit is set), so we do not call it free. ([results](results/phase3_fa_off_kld.md)) An 8-bit KV cache (a different setting) gave no speed gain at 2048 tokens (not clear at 8192, [paper 4](papers/04-flash-attention-off-speedup.md)).
5. **A new attention kernel for long chats makes SmallThinker 34% faster at 2048 tokens (38.8 to 52.0 tokens/s) and 73% faster at 8192 tokens (18.9 to 32.8)**, with no clear change at an empty chat. ([paper 5](papers/05-new-attention-kernel.md), [speed results](results/phase3_kernel_speed.md))
   - **Other thread counts.** At 2048 tokens the gain was 33 to 36% with 4, 5 and 6 threads (35.5, 32.7 and 33.8%; one old-code launch with 4 threads began with the machine 42% busy, and without it the 4-thread gain is 34.4%). We did not test whether the gain differs between thread counts. ([results](results/phase3_kernel_threads.md))
   - **Against other settings.** It beats turning flash attention off by 17% at 8192 tokens (clear) and by about 10% at 2048 tokens (not clear). Against the unmodified official build, which was 4 and 13 percent faster than our own build's old code at 2048 and 8192 tokens, it is 1.29 and 1.53 times as fast (52.0 against 40.4, and 32.8 against 21.4).
   - **A second model.** On Llama 3.2 3B it is 15.5% faster at 2048 tokens (13.14 to 15.18 tokens/s, clear) and not clearly different from turning flash attention off (+2%). ([results](results/phase3_kernel_llama_speed.md))
   - **Tests.** It passed every test we ran: all 6218 flash-attention cases of llama.cpp's own backend test (only some of them reach the new kernel) and our own float64 comparison, where its largest error was smaller than the stock kernel's (2.9e-6 against 9.9e-6). The patch is in [patches](patches). ([correctness results](results/phase3_kernel_correctness.md))
   - **Answers.** It moves the model's answers no more than a change of thread count does (mean KL divergence 0.0042 to 0.0045 against 0.0045 to 0.0046), so it is inside the noise level of this model. That test used contexts of up to 512 tokens only, and the noise level rests on two controls. ([answer-shift results](results/phase3_kl_controls.md))
6. **A smaller output head makes SmallThinker faster and changes its answers a little.** The output head is 191 MB of the 551 MB the model reads for each token.
   - **Speed.** Stored in fewer bits it ran at 65.9 tokens/s (Q5_K, +7.3%), 68.8 (Q4_K, +11.9%) and 69.4 (Q4_0, +13.0%) against 61.5 for the original in the same run (4 threads, empty chat, all three clear). ([speed](results/phase3_head_fast2.md))
   - **Answer shift.** The top token changes for 1 token in 21, 12 and 8 (KL divergence 0.005, 0.019 and 0.036 against a noise level of about 0.0045). At 4.5 bits the shift is 4 to 8 times the noise level; at 5.5 bits the average shift is at the edge of the noise level while the typical token shifts more than in the controls (median 2.6 times the noise). ([answer shift](results/phase3_head_kld.md))
   - **Questions.** On the 30-question tests the Q5_K head scored 21, 30, 25 and the Q4_K head 19, 30, 23 (math, code, instructions) against 23, 30, 25 for the original, which is inside the noise of 30 questions. ([questions](results/phase3_quality_heads.md))
7. **Other programs on the PC matter a lot.** With Roblox Studio drawing on the integrated graphics, the measured memory read speed fell from 41 to 22–24 GB/s, and with a download running (machine about 67% busy, cause not identified) to 25 GB/s. ([results](results/phase3_pc_noise.md))
8. **Nine more models run on the CPU alone, and none is faster than SmallThinker.** On a quiet PC the fastest of them write 32 to 37 tokens/s with an empty chat (DeepSeek-R1-Distill-1.5B, Ling-3.0-tiny, LFM2.5-8B-A1B, LFM3-1.7B) and 28 to 31 with 2048 tokens of chat. DeepSeek-R1-0528-8B writes 7.6. On the same 30-question tests as paper 2, the four smaller new models (Ling-3.0-tiny, Gemma-4-E2B, LFM2.5-8B-A1B, LFM3-1.7B) answer about as well as the paper 2 models of similar size, and none is clearly better or worse than SmallThinker ([answers](results/phase3_quality_small.md)). ([survey](docs/MODEL_SURVEY.md), [results](results/phase3_survey_table.md))
9. **Big models run too, slowly.** Qwen4-35B-A3B, Inkling 2 Mini and Ternary-Bonsai-2.5-27B write about 8, 9 and 4 tokens/s with no graphics card. The Qwen4 file (Unsloth's smallest, UD-IQ1_S: 19.8 GiB, 21.3 GB in two parts) is bigger than the 15.4 GiB of memory Windows sees in this PC. On a 10-question math quiz Qwen4 got 10 right and Inkling 9, which is too few questions to say more. GLM 5.3 (at least 75 GB) does not fit. ([results](results/phase3_survey_big_table.md), [quiz](results/phase3_quality_probe.md), [evidence](docs/RUN_ON_CPU.md))
10. **The fastest thread count changed with the chat length** (SmallThinker, official build). With an empty chat 4 threads gave the highest speed (64.5 tokens/s), clearly above 3 and 6 threads and not clearly above 5 (without one low 5-thread launch, 4 against 5 would be clear). With 2048 tokens of chat 5 threads were 6% faster than 4 (clear) and not clearly different from 6. ([results](results/phase3_st_threads.md))
11. **A pruned output head reaches about 70 tokens/s in a real chat, at a cost we can only partly state.** It keeps 65,536 of the 152,000 head rows byte for byte; every other token can never be written. It needs a patched llama.cpp and a model file 83 MB bigger.
   - **Speed.** 73.7 tokens/s against 61.8 for the original in the same run (+19.2%, clear), 75.7 against 62.0 in a second run (+22.0%, clear) and 75.2 against 62.7 in a third run with the final version of the patch (+19.9%). With real text instead of `llama-bench` it wrote 70.1 tokens/s greedy against 60.3 for the original (decode only; 68.7 with the sampling time included). ([speed](results/session2_prune.md))
   - **Answer shift.** On the 6,120 scored positions of our answer-shift text the top token stays the same at 99.69% (99.81% over all 12,288 positions, counted offline) and at 99.52% of chat-answer positions (counted offline), but all of the 40 most likely tokens are kept only 84% and 60% of the time.
   - **Questions.** It scored 20, 29, 22 twice on the 30-question tests, against 23, 30, 25 for the original and 21, 30, 24 for the same file with the pruned path switched off. Changing the server program alone moves the answers about as much, so these tests cannot measure the cost; two questions look lost. Text that needs a dropped token can come out wrong; two examples, found after looking at the answers: a function name `parse_music` came out as `parse_musics`, and `RENEWABLE ENERGY` as `RENWABLE POWER`. ([answers](results/phase3_quality_pruned_head.md), [patches](patches))
   - **Copying.** The kept list misses 10% of the tokens of a Luau script prompt. With the head on, answers to all four copy prompts of the speculation test were wrong in ways the head-off answers were not: a Luau edit wrote `FindFirstChild("Coin")` for `FindFirstChild("Coins")`, a Python edit wrote the key `"Quantity"` for `"quantity"` (a KeyError), and all 6 answers to a JSON edit renamed seven keys (`max_players` became `max_users`). Found after the runs; one prompt per type, 3 requests per cell. ([results](results/session2_speculation.md))
12. **A tiered output head keeps every token possible and is about 8% faster.** It keeps 65,536 rows exactly (a different list from the pruned head's, not published yet because the licence of one of its sources is unclear) and stores the other 86,400 in 2 bits: 126 MB read per token instead of 191.
   - **Speed.** 67.9 tokens/s against 62.7 for the original in the same run (+8.2%, clear) and, in real text, 63.5 against 60.4 (+5.1%, clear). That is less than the speed model predicted (+12%). In the same run the tiered head was 2.8% (not clear) and 3.7% (clear, real text) slower than the Q4_0 head. A first timing run was discarded under its own rule (too many launches began with the machine busy). ([results](results/session2_tier.md))
   - **Answer shift.** KL divergence 0.0042 (top token the same at 99.49% of positions, perplexity +0.33%), against 0.0365 for the Q4_0 head.
   - **Questions.** 22, 30, 22 on the 30-question tests in one run; it did not lose the two questions the pruned head loses. ([answers](results/phase3_quality_pruned_head.md))
13. **Reading fewer experts per token is faster and fails our answer-shift rule.** Three instead of four experts per token is a one-byte change in the file.
   - **Speed.** 3 experts ran at 68.4 tokens/s against 60.5 for the original in the same run (+13%, clear; +10.7% without four launches that began above 30% machine load), and 2 experts at 76.5 (+26%).
   - **Answer shift.** The top token changed for 1 token in 6 (3 experts, KL 0.14) and 1 in 3 (2 experts, KL 0.62), and perplexity rose by 7% and 48%. We did not run question tests. ([results](results/session2_topk.md))
14. **Ideas that do not work.**
   - **Output head and cache.** (a) A provably exact fallback for the pruned head certified 0% of positions. (b) Dropping the fourth expert only when its routing weight is small removes 2.5% of expert reads, because the four weights are nearly equal. (c) Keeping the hottest weights in the 16 MB L3 cache gains at most about 3% by arithmetic (16 of 551 MB).
   - **Neuron skip.** Skipping the switched-off neurons inside the experts was calculated at +5 to +6% from a replay of real routes. The built prototype is exact against a dense op in its own weight layout but not faster: 62.5 against 63.1 tokens/s for the stock path (-1.0%, not clear), because the plain weight layout it needs costs at least as much as the skip saves. Against the stock program it also shifts the output by a mean KL of 0.0052, which is what turning weight repacking off does too (0.006, and 7.6% slower). ([results](results/session2_b0.md))
   - **Experts in fewer bits.** Re-quantising the experts of the local file to Q3_K, Q3_K for gate and up only, and Q2_K gives a mean KL of 0.10, 0.064 and 0.32, all failing our bar (0.0365 and same top 88%). ([all levers on one page](docs/SPEED_LEVERS.md))
15. **N-gram speculation makes SmallThinker write 112 to 139 tokens/s when its answer reproduces its prompt.** `llama-server` guesses the next tokens from repeats in the text so far and checks the guess in one batch (`--spec-type ngram-simple` or `ngram-mod`; a user variable on this PC had `ngram-simple` on for every server run).
   - **Speed.** Off to on, 4 threads, one slot, 256 tokens, greedy, with the PC's `ngram-simple`: a code prompt 56.5 to 138.5 tokens/s (+145%), a Luau prompt 57.2 to 131.4 (+130%), a JSON edit 56.3 to 82.7 (+47%), a summary that quotes its text 56.7 to 122.2 (+116%, with `ngram-mod`), a free essay 59.7 to 59.1 (it drafts nothing, no change). ([results](results/session2_speculation.md))
   - **What the answers were.** On the code and Luau prompts the model did not make the requested change: its answer (the same with and without speculation) reproduced the input, which is the best case for drafting. Answers that did make a requested change gained less: 1.15 times for the one code rename (on another build), 1.3 to 1.5 times for the JSON edit, -38 to +7 percent for a refactor. The official program's gain on the requested code and Luau edits was not measured.
   - **Cost.** Where the text was unchanged it costs no answer quality. On the official program `ngram-mod` kept every text and was never harmful on the six prompts (on the research session's own v2 build it changed two texts); `ngram-simple` appended " (120 words)" to the summary in every request, and a refactor that renames identifiers got slower with it: -5.8% with the PC's own setting and -38% with a wide draft.
   - **Limits.** One model, six prompts written for the test, 4 requests per cell. Do not combine it with the pruned head: the pair was slower than speculation alone on four of six prompts. A server speed figure needs the prompt type and the setting written next to it. ([all levers on one page](docs/SPEED_LEVERS.md))
16. **Many requests at once pass 100 tokens/s in total, not for each one.** SmallThinker wrote 106 to 111 tokens/s in total with 8 requests (about 14.5 each) and 149 to 152 with 16 (about 10 each), against 50.7 with one request in the same run (8 threads, 3 launches each, no speculation, prompt reading included).
   - **Cost.** The context is shared out (2,048 tokens per request with 8, 1,024 with 16 in our setup), only 2 of the 32 answers in a batched launch matched the one-request answers byte for byte, and none was graded. ([how](docs/REACHING_100.md))
17. **On code edits, a small Qwen model passes 100 tokens/s of writing speed, and often gets the edit wrong.** Qwen2.5-Coder-1.5B with `ngram-simple` wrote 110 to 145 tokens/s on four of six edit tasks in all three runs, against 28 without it (one run each); the other two tasks reached 86 to 92, against 21.
   - **What you wait.** Counting the time to read the prompt, the four fast tasks came to 77 to 92 tokens/s. The one correct edit took 17.2 seconds instead of 61.6.
   - **Correctness.** Only one of the six edits was exactly right. On the 30-question tests the model scored 14, 27, 15 (math, code, instructions).
   - **A bigger model.** Qwen2.5-Coder-3B got two edits right and stayed below 80 tokens/s. Its licence allows non-commercial use only. ([paper 6](papers/06-qwen-coder-edit-speculation.md))

## benchmarks

<div align="center">
  <h1>101.9 tok/s</h1>
  <p>Qwen2.5-0.5B-Instruct · trimmed output head · one real chat · 4 CPU threads · CPU-only (<a href="papers/08-100-tokens-per-second-in-one-chat.md">paper 8</a>)</p>
  <p>64 tok/s for SmallThinker-4B-A0.6B unmodified (empty chat, quiet PC), and 138 tok/s when the answer reproduces its prompt (n-gram speculation in <code>llama-server</code>; one prompt where the model echoed its input; free text is not faster)</p>
</div>

#### every model we ran

All 24 models this project has run on this PC, roughly fastest first (numbers measured in different ways do not rank
exactly). Tokens per second written, labelled by
how they were measured: **bench** = `llama-bench`, empty chat, generation only; **chat** = a real `llama-server` chat reply,
the server's own timing; **edits** = writing speed on code-edit tasks; **pilot** = one launch, a first look. "Best with
our changes" uses our patches or settings (trimmed output head, the model's own draft layer, fewer experts, speculation),
named in each row; it is never a different model. Test score = correct answers of 30 math (GSM8K), 30 code (HumanEval) and
30 instruction (IFEval) questions, total of 90; "-" = not tested. Each number comes from the paper or table in the last
column; read the notes there before comparing rows measured in different ways.

| Model | Type | Plain | Best with our changes | Test score (of 90) | Source |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct (Q4_0) | dense, 0.5B | 86.8 chat | **101.9 chat**, trimmed head (every reply over 100) | 27 official, 31 trimmed (31 untrimmed in the same program) | [paper 8](papers/08-100-tokens-per-second-in-one-chat.md) |
| Qwen3-0.6B (Q4_0) | dense, 0.6B | 86.7 bench; 74-77 chat (pilot) | 98.3 bench, 80-83 chat (pilot), trimmed head | - | [paper 8](papers/08-100-tokens-per-second-in-one-chat.md) |
| SmallThinker-4B-A0.6B (Q4_0) | mixture of experts, 0.6B active | 62.8 bench (quiet PC); 56.8 chat (pilot) | 66.1 chat (pilot), trimmed head; 75.3 with 3 experts (instructions 24 to 19); 112-139 on answers that copy their prompt, n-gram speculation | 78 (paper 2); 73 trimmed head, 70 with 3 experts | [paper 2](papers/02-eight-model-benchmark.md), [paper 8](papers/08-100-tokens-per-second-in-one-chat.md), result 15 above |
| Qwen3.5-0.8B (Q4_0, with MTP layer) | dense, 0.8B | 51.0 chat | **64.5 chat**, trimmed head + its own draft layer (MTP); 60.5 head only | 40 official, 45 trimmed (43 untrimmed in the same program) | [paper 7](papers/07-qwen35-past-60-in-a-real-chat.md) |
| Qwen2.5-Coder-1.5B (Ollama Q4_K_M) | dense, code | 27.6-28.0 edits | 110-145 edits on 4 of 6 tasks, n-gram speculation (1 of 6 edits right) | 56 | [paper 6](papers/06-qwen-coder-edit-speculation.md) |
| Ternary-Bonsai-2 2B | ternary | 48.3 bench | - | 59 | [paper 2](papers/02-eight-model-benchmark.md) |
| DeepSeek-R1-Distill-Qwen-1.5B (Q4_K_M; Q4_0 in paper 9) | dense, distilled | 36.8 bench; 36.4 chat | 39.1 chat, trimmed head; 161-166 total with 16 chats at once (about 10.7 each) | - | [survey](docs/MODEL_SURVEY.md), [paper 9](papers/09-four-big-asks-on-one-small-pc.md) |
| BitNet b1.58 2B4T (community file) | ternary | 39.2 bench | - | 2 (the file prints nonsense) | [paper 2](papers/02-eight-model-benchmark.md) |
| Ling-3.0-tiny | mixture of experts | 36.3 bench | - | 78 | [survey](docs/MODEL_SURVEY.md) |
| LFM2.5-8B-A1B | mixture of experts | 35.9 bench | - | 71 | [survey](docs/MODEL_SURVEY.md) |
| Qwen3.5-2B (Q4_K_M; Q4_0 in paper 7) | dense, 2B | 24.9 bench (quiet PC); 26.2 bench (Q4_0) | 32.7 bench, 65,536-row head (answer cost not measured on the 2B; this trim broke answers on the 0.8B and 4B) | 62 | [paper 2](papers/02-eight-model-benchmark.md), [paper 7](papers/07-qwen35-past-60-in-a-real-chat.md) |
| LFM3-1.7B | dense | 32.2 bench | - | 70 | [survey](docs/MODEL_SURVEY.md) |
| Qwen2.5-Coder-3B (Ollama Q4_K_M) | dense, code | 14.6-14.9 edits | 74-78 edits on 3 of 6 tasks, n-gram speculation (2 of 6 edits right) | - | [paper 6](papers/06-qwen-coder-edit-speculation.md) |
| Gemma-4-E2B | dense with lookup tables | 22.9 bench | - | 79 | [survey](docs/MODEL_SURVEY.md) |
| Ternary-Bonsai-2 4B | ternary | 21.2 bench | - | 80 | [paper 2](papers/02-eight-model-benchmark.md) |
| Qwen3.5-4B (Q4_K_M; Q4_0 in paper 7) | dense, 4B | 10.6 bench (quiet PC); 12.1 chat (Q4_0) | 18.3 chat, its own draft layer (MTP); 18.2 with trimmed head + MTP in a noisier run (1.87 times its stock there) | 84 (paper 2); 80 official Q4_0, 80 trimmed | [paper 2](papers/02-eight-model-benchmark.md), [paper 7](papers/07-qwen35-past-60-in-a-real-chat.md) |
| Llama-3.2-3B | dense | 17.7 bench | - | 70 | [paper 2](papers/02-eight-model-benchmark.md) |
| Qwen3-4B-Instruct | dense | 13.5 bench | - | 81 | [paper 2](papers/02-eight-model-benchmark.md) |
| Gemma 4 12B (QAT, UD-Q4_K_XL) | dense, 12B | 5.2 chat | 13.2 chat, its own draft model (MTP), same text | - | [paper 9](papers/09-four-big-asks-on-one-small-pc.md) |
| gpt-oss-20b (MXFP4) | mixture of experts | 11.6 chat | 12.8 chat, its EAGLE-3 draft model | - | [paper 9](papers/09-four-big-asks-on-one-small-pc.md) |
| Qwen4-35B-A3B (UD-IQ1_S, bigger than RAM) | mixture of experts | 8.1 bench (survey); 11.1 chat | 11.9 chat, 160 of 256 experts + its own draft layer (MTP) | 10 of 10 on a math quiz | [survey](docs/MODEL_SURVEY.md), [paper 9](papers/09-four-big-asks-on-one-small-pc.md) |
| Inkling 2 Mini (UD-IQ2_XXS) | mixture of experts | 9.0 bench | - | 9 of 10 on a math quiz | [survey](docs/MODEL_SURVEY.md) |
| DeepSeek-R1-0528-Qwen3-8B | dense, distilled | 7.6 bench | - | - | [survey](docs/MODEL_SURVEY.md) |
| Ternary-Bonsai-2.5-27B | ternary | 3.8 bench | - | - | [survey](docs/MODEL_SURVEY.md) |

Speed is tokens per second written (decode) at the best thread count for each model: the mean of 5 repeats inside one launch ([paper 2](papers/02-eight-model-benchmark.md)). Other launches differed by up to 15% (Llama) and 3% (SmallThinker), so read these as rough values. Quality is the share of the first 30 questions of each test answered correctly, so the intervals are wide.

| Model | Type | Threads | Empty chat (paper 2) | Empty chat, quiet PC (Phase 3) | 2048-token chat (paper 2) | GSM8K (math) | HumanEval (code) | IFEval (instructions) |
|---|---|---|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B | mixture of experts | 4 | **60.9** | **62.8** | **38.4** | 77% | 100% | 83% |
| Ternary-Bonsai-2 2B | ternary | 8 | 46.8 | 48.3 | 33.7 | 70% | 60% | 67% |
| BitNet b1.58 2B4T (community file) | ternary | 6 | 35.8 | 39.2 | 22.8 | 3% (the file prints nonsense) | 0% | 3% |
| Qwen3.5-2B | dense | 4 | 24.6 | 24.9 | 22.6 | 67% | 63% | 77% |
| Ternary-Bonsai-2 4B | ternary | 8 | 19.9 | 21.2 | 17.5 | 87% | 93% | 87% |
| Llama-3.2-3B | dense | 5 | 15.3 | 17.7 | 11.4 | 87% | 83% | 63% |
| Qwen3-4B-Instruct | dense | 6 | 11.7 | 13.5 | 8.6 | 93% | 97% | 80% |
| Qwen3.5-4B | dense | 6 | 9.0 | 10.6 | 8.6 | 93% | 100% | 87% |

<sub>The paper 2 columns use unmodified llama.cpp b13024 (CPU backend); no other heavy work was started on purpose, but the machine load was not recorded. The quiet-PC column is the same models and thread counts measured again in Phase 3 (3 launches each in random order, load recorded, no launch above 30% busy; [results](results/phase3_survey_old_table.md)). It is 1 to 18 percent higher, and we do not know why (other programs running during paper 2 is one possibility).</sub>

#### model survey (Phase 3, quiet PC, official llama.cpp b13024, CPU only)

Nine more models, all with the official llama.cpp build on a quiet PC; the three big ones were timed in a shorter way (see the note below the table) ([survey](docs/MODEL_SURVEY.md), [table](results/phase3_survey_table.md)). Speeds are tokens per second; "2048-token chat" means 2048 tokens of earlier chat.

| Model | Type | File | Threads | Empty chat | 2048-token chat |
|---|---|---|---|---|---|
| SmallThinker-4B-A0.6B (reference, same run) | mixture of experts | 2.3 GiB | 6 | 61.3 | 40.9 |
| DeepSeek-R1-Distill-Qwen-1.5B | dense, distilled | 1.0 GiB | 4 | 36.8 | 28.3 |
| Ling-3.0-tiny | mixture of experts | 4.5 GiB | 6 | 36.3 | 31.2 |
| LFM2.5-8B-A1B | mixture of experts | 4.5 GiB | 4 | 35.9 | 30.7 |
| LFM3-1.7B | dense | 1.0 GiB | 4 | 32.2 | 29.3 |
| Gemma-4-E2B | dense with lookup tables | 2.9 GiB | 4 | 22.9 | 20.1 |
| Inkling 2 Mini (UD-IQ2_XXS) | mixture of experts | 7.9 GiB | 6 | 9.0 | not measured |
| Qwen4-35B-A3B (UD-IQ1_S, Unsloth's smallest file) | mixture of experts | 19.8 GiB (21.3 GB, 2 files) | 6 | 8.1 | not measured |
| DeepSeek-R1-0528-Qwen3-8B | dense, distilled | 4.7 GiB | 4 | 7.6 | 6.1 |
| Ternary-Bonsai-2.5-27B | dense ternary | 7.1 GiB | 6 | 3.8 | not measured |

<sub>The thread count of each model comes from a quick test and is good, not necessarily the best (SmallThinker at 4 threads writes 62.8 to 64.5 with an empty chat). The Inkling, Qwen4 and Bonsai-27B rows used 3 blocks of 2 repeats of 64 tokens, empty chat only; two of their nine launches began with the machine more than 30% busy (59% and 66%, one of them Qwen4's lowest). The Qwen4 file is bigger than the memory of this PC (19.8 GiB against 15.4 GiB visible). Its first repeat was slower than its second in all three launches (4.4 and 4.1 tokens/s in two); we did not test why (reading the file from the SSD is one guess). Mean 8.1, range 6.9 to 10.1; without the launch that began with the machine 59% busy the mean is 8.7. Three complete live runs wrote 9.0, 9.4 and 9.8 tokens/s after the first token (through `llama-server`, which on this PC had n-gram self-speculation switched on by a user setting; the kept log is trimmed, so we cannot show whether it drafted, and in the quiz of the same model about 1 percent of the tokens came from accepted drafts; see [How we measure](docs/HOW_WE_MEASURE.md)). A 10-question math quiz of the two biggest models is in [results](results/phase3_quality_probe.md). The four smaller new models answered the same 30 questions per test as paper 2 (math / code / instructions out of 30): Ling-3.0-tiny 28 / 27 / 23, Gemma-4-E2B 27 / 29 / 23, LFM2.5-8B-A1B 26 / 26 / 19, LFM3-1.7B 25 / 25 / 20, against 23 / 30 / 25 for SmallThinker; thirty questions are too few to rank them ([results](results/phase3_quality_small.md)).</sub>

#### proof that it runs on the CPU only

A real screenshot of two console windows while Qwen4-35B-A3B writes an answer on this PC. Left: the answer as it is written. Right: live stats about once per second (up to two seconds behind the left window; the graphics line counts every program on the PC, not only the model). The llama.cpp build has no graphics backend and lists no device ([evidence](results/proof/llama-cpp-b13024-cpu-build.txt)). A short hidden question runs first so that the model is loaded, and the speed shown is an average since the first token. The answer text is the model's own and was not checked. More runs, logs and how to repeat them: [docs/RUN_ON_CPU.md](docs/RUN_ON_CPU.md).

![Qwen4-35B-A3B answering on the CPU only, with live stats](results/proof/qwen4-live-2.png)

#### long chats with the new attention kernel (Phase 3, quiet machine, load recorded)

SmallThinker-4B-A0.6B, 4 threads, mean of 4 launches ([details](results/phase3_kernel_speed.md)):

| Context | Old code | Flash attention off | **New kernel** | Official llama.cpp |
|---|---|---|---|---|
| empty | 61.7 | 60.4 | **63.4** | 63.3 |
| 2048 tokens | 38.8 | 47.4 | **52.0** | 40.4 |
| 8192 tokens | 18.9 | 28.0 | **32.8** | 21.4 |

On this quieter machine the empty-chat speed of the official build is 63.3, higher than the 60.9 of paper 2 (paper 2 did not record the machine load, so other programs may have been running).

<sub>The kernel table uses our own build of llama.cpp b13024 with the patch (one program, with switches for the old code, flash attention off and the new kernel), except the last column, which is the unmodified official binary.</sub>

#### speed levers on SmallThinker (Phase 3, 4 threads, empty chat)

Each row is from its own blocked run, and the original in that run (in brackets) was not equally fast in every run (60.5 to 62.7; 63.7 on average in the quiet runs), so compare each speed with its own bracket, not with the first row. The gains in the `llama-bench` rows passed our rule for "clear". The speculation row is `llama-server` on written prompts, with its own originals, and its free-essay change is not clear. [All levers, their costs and what was not tested](docs/SPEED_LEVERS.md).

| Change | Speed (tokens/s), original in the same run in brackets | Gain in its run | What it costs |
|---|---|---|---|
| none (official llama.cpp) | 63.7 (mean of 12 quiet launches) | | |
| output head in 5.5 bits | 65.9 (61.5) | +7.3% | small shift of the answers (top token changes for 1 in 21) |
| output head in 4.5 bits | 68.8 to 69.4 (61.5) | +11.9% to +13.0% | clear shift (top token changes for 1 in 12 to 8) |
| tiered output head (126 MB head) | 67.9 (62.7); 63.5 in real text (60.4) | +8.2%; +5.1% in real text | small shift (KL 0.0042); every token stays possible |
| pruned output head (65,536 of 152k rows) | 73.7 (61.8), 75.7 (62.0) and 75.2 (62.7); about 70 in a real chat | +19.2%, +22.0%, +19.9% | tokens outside the list can never be written; two of 90 test questions look lost |
| 3 experts per token | 68.4 (60.5) | +13% | fails the answer-shift rule |
| 2 experts per token | 76.5 (60.5) | +26% | fails the answer-shift rule |
| n-gram speculation (`llama-server --spec-type ngram-mod`) | code prompt, echoed 133.0 (56.5), Luau prompt, echoed 117.8 (57.2), JSON edit 73.4 (56.3), summary 122.2 (56.7), free essay 60.6 (59.7); with `ngram-simple` 138.5, 131.4, 82.7 | +135%, +106%, +30%, +116%, +1.5% | no quality cost where the text is unchanged; never harmful with `ngram-mod` on the official program; `ngram-simple` changed the summary text and slowed a refactor by 6% |

#### code edits with Qwen2.5-Coder (n-gram speculation, writing speed)

Each task asks for one small change in a Python file and the whole file back. `-t 4 -tb 8`, official llama.cpp b13024; "on" is `--spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 128` (not the default sizes), three runs; "off" is one run. "Writing speed" leaves out the time to read the prompt ([paper 6](papers/06-qwen-coder-edit-speculation.md), [raw results](benchmarks/session2/exp_100q/confirm/results.jsonl)).

| Task | 1.5B off | 1.5B on | 1.5B edit right? | 3B off | 3B on | 3B edit right? |
|---|---|---|---|---|---|---|
| rename a variable (prompts) | 27.7 | 137 | yes | 14.6 | 74 to 75 | yes |
| add a last line | 27.9 | 141 to 145 | no | 14.9 | 78 | no |
| change one number | 28.0 | 137 to 139 | no | 14.9 | 74 to 76 | yes |
| add a first line | 27.6 | 110 to 111 | no | 14.6 | 41 to 42 | no |
| rename a function | 21.3 | 91 to 92 | no | 12.0 | 29 | no |
| rename a variable (order) | 21.3 | 86 to 90 | no | 12.0 | 44 | no |

<sub>Two launches began with the machine more than 30% busy: the one that gave all six 1.5B "off" values (36%), and one 3B "on" launch (60%).</sub>

## hardware

| | |
|---|---|
| **Processor** | AMD Ryzen 7 5700G (8 cores / 16 threads, AVX2, no AVX-512) |
| **Memory** | 16 GB DDR4-3200, dual channel (two 8 GB modules) |
| **Acceleration** | CPU only; no GPU offload |
| **Inference backend** | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13024 |
| **Operating system** | Windows 11 |

### memory bandwidth

| Threads | Mean of 3 launches (20 passes each) | 60-second sustained run |
|---|---|---|
| 2 | 38.2 GB/s | |
| 3 | 37.6 GB/s | **41.7 GB/s** |
| 4 | 33.8 GB/s | |
| 8 | 25.2 GB/s | 25.3 GB/s |
| 16 | 23.3 GB/s | |

More threads do not mean more memory bandwidth on this PC. We do not know why yet. A guess we have not tested is that too many simultaneous streams hurt the memory modules (for example if they are single-rank, which we did not check).

### what else was running

| Running at the same time | Measured read speed (3 threads) |
|---|---|
| nothing else | 41.3 GB/s |
| Roblox Studio drawing a 3D scene | 21.6 and 24.0 GB/s (two readings) |
| a model download in progress (machine about 67% busy, cause not identified) | 25.0 GB/s |

The integrated graphics chip shares the processor's memory, which is the likely reason for the Studio case. Details and caveats are in [results/phase3_pc_noise.md](results/phase3_pc_noise.md).

## reproduce

You need Windows, a recent AVX2 processor, the llama.cpp b13024 CPU build, and the model files. Close other programs first.

The scripts assume this folder layout, which is not in the repository (see `.gitignore`): `models/` for model files, `tools/llama.cpp-b13024/` for the official CPU build, `tools/src/llama.cpp-b13024/` for the unpacked source, and `.venv/` with cmake and ninja (the kernel build also needs Visual Studio 2022 Community). The scripts in [benchmarks/setup](benchmarks/setup) download most of the models from Hugging Face and check their SHA256; Llama-3.2-3B, Qwen3-4B and Qwen2.5-Coder are not covered.

```powershell
# memory speed (build once with: cl /O2 /arch:AVX2 membw.c)
benchmarks\membw\membw.exe --modes read --threads 3 --mib 1024 --passes 20

# the attention kernel (needed by the next test): copy the unpacked source, patch the copy, build it
Copy-Item -Recurse tools\src\llama.cpp-b13024 tools\src\llama.cpp-b13024-gqa
git apply -p2 --directory=tools/src/llama.cpp-b13024-gqa patches\ggml-cpu-fa-gqa-decode.patch
powershell benchmarks\phase3\build_gqa.ps1

# blocked, randomized A/B speed test of settings (specs are declared before the run)
python benchmarks\phase3\speed_ab.py benchmarks\phase3\spec_kernel_st.json

# speed of a list of models with the same method (quick thread test, then blocked timing)
python benchmarks\phase3\model_survey.py survey models\MODEL1.gguf models\MODEL2.gguf
python benchmarks\phase3\survey_table.py survey

# proof that a model runs on the CPU only: the full log and a picture of it go to results\proof
python benchmarks\phase3\make_proof.py LABEL models\MODEL.gguf 4 96
python benchmarks\phase3\make_proof_ollama.py LABEL OLLAMA_MODEL_NAME 4 96

# how far a change moves the model's answers (KL divergence against the original)
python benchmarks\phase3\kld_compare.py text
python benchmarks\phase3\kld_compare.py base models\MODEL.gguf TAG
python benchmarks\phase3\kld_compare.py cmp models\OTHER.gguf TAG LABEL -- --flash-attn off

# the second research session's experiments (pruned and tiered head, speculation sweep, skip timing,
# parallel requests, code edits with Qwen2.5-Coder): see benchmarks\session2\README.md
```

## roadmap

| Phase | Status |
|---|---|
| Literature review and hypotheses ([RESEARCH](docs/RESEARCH.md), [HYPOTHESES](docs/HYPOTHESES.md)) | Complete |
| Hardware and memory bandwidth measurements | Complete |
| Baseline speed of eight small models | Complete |
| Quality evaluation (GSM8K, HumanEval, IFEval, 30 questions each) | Complete; larger runs planned |
| Where the time goes at long context | Complete |
| Long-context speed-up by turning flash attention off | Complete; the answers move by about the noise level (at its edge) |
| New attention kernel for long context | Built, passed every test we ran, and measured: +34% at 2048 tokens, +73% at 8192; second-model check done; answers inside the noise level (tested up to 512 tokens of context) |
| Reading fewer bytes per token (output head, experts, neuron skip) | Measured: pruned head +19 to +22% (but it miscopies identifiers), tiered head +8%, fewer experts fail the answer-shift rule, the neuron-skip prototype is not faster ([all levers](docs/SPEED_LEVERS.md)) |
| N-gram speculation (`llama-server`) | SmallThinker, six prompts: 112 to 139 tokens/s where the answer reproduces its prompt, little or nothing on free text ([results](results/session2_speculation.md)). Qwen2.5-Coder, six edit tasks: over 100 tokens/s of writing speed on four with the 1.5B, one edit correct ([paper 6](papers/06-qwen-coder-edit-speculation.md)). Edits on ordinary source files and draft-model speculation are not tested |
| 100 tokens/s ([page](docs/REACHING_100.md)) | Reached in one ordinary chat by a small model, Qwen2.5-0.5B-Instruct with a trimmed head: 101.9 ([paper 8](papers/08-100-tokens-per-second-in-one-chat.md)); in total with 8 or more requests at once; and in writing speed on some copy-heavy answers. Not by a smart model in one chat: SmallThinker-4B-A0.6B reached about 66 with a 91,349-row trimmed head in a pilot (its answer cost not yet separated from noise) ([paper 8](papers/08-100-tokens-per-second-in-one-chat.md)) |
| Wider survey of recent open models, CPU only | Speed measured for nine more models, including Qwen4-35B-A3B; 30-question answer checks done for four of them, a 10-question quiz for the two biggest |
| Models that are smart, fast, small and light together (an app or MCP server stays open) | Planned, not started |
| Training and fine-tuning on a CPU only ([page](docs/TRAINING_ON_CPU.md), [update](docs/TRAINING_FIRST_EXPERIMENTS.md)) | Literature research done and updated with a plan for five first experiments; nothing trained or timed yet |
| Reproducible cross-hardware evaluation | Planned |

## papers

Plain-language write-ups of what we measured. Licensed CC BY 4.0, see [LICENSE-PAPERS.md](LICENSE-PAPERS.md).

1. [Why small AI models are slow on ordinary CPUs: a memory bandwidth study](papers/01-memory-bandwidth-limits.md)
2. [Speed, memory use, and accuracy of eight small language models on a Ryzen 7 5700G](papers/02-eight-model-benchmark.md)
3. [Where does the time go when a language model reads a long context? Per-operation timing on a CPU](papers/03-context-slowdown-profiling.md)
4. [A setting that speeds up long context on a CPU: turning flash attention off](papers/04-flash-attention-off-speedup.md)
5. [A faster attention step for long context on a CPU: our own kernel for one-token generation](papers/05-new-attention-kernel.md)
6. [Past 100 tokens per second on a CPU with a Qwen model, for one kind of work: code edits](papers/06-qwen-coder-edit-speculation.md)
7. [Qwen past 60 tokens per second in a real chat on a CPU: a trimmed output head and Qwen3.5's own draft layer](papers/07-qwen35-past-60-in-a-real-chat.md)
8. [100 tokens per second in one real chat on a CPU: Qwen2.5-0.5B-Instruct with a trimmed output head](papers/08-100-tokens-per-second-in-one-chat.md)
9. [Four big asks on one small PC: gpt-oss-20b, Qwen4-35B-A3B, DeepSeek-R1 and Gemma 4 12B on a CPU](papers/09-four-big-asks-on-one-small-pc.md)

Scripts are in [benchmarks](benchmarks), patches in [patches](patches), and raw and summary results in [results](results) (start with the [index](results/README.md)), except the 100 tokens/s and code-edit runs, whose data is in [benchmarks/session2](benchmarks/session2).

## documentation

- [docs/RESEARCH.md](docs/RESEARCH.md): the literature review, the math of the memory limit, and the experiment plan we started from (written before any measurement; it has an update note at the top).
- [docs/HYPOTHESES.md](docs/HYPOTHESES.md): the scoreboard of what we predicted and what held up.
- [docs/MODEL_SURVEY.md](docs/MODEL_SURVEY.md): which top open models can run on a 16 GB CPU-only PC, and the calculated and measured speeds.
- [docs/RUN_ON_CPU.md](docs/RUN_ON_CPU.md): how to load and run a model with no graphics card (llama.cpp and Ollama), with proof logs of our runs.
- [docs/REACHING_100.md](docs/REACHING_100.md): the push for 100 tokens/s: reached for many requests at once and for answers that copy their input (written before a small model reached it in one ordinary chat, [paper 8](papers/08-100-tokens-per-second-in-one-chat.md)).
- [docs/TRAINING_ON_CPU.md](docs/TRAINING_ON_CPU.md): what it should take to train and fine-tune models with no graphics card (research and arithmetic, not yet tested).
- [docs/TRAINING_FIRST_EXPERIMENTS.md](docs/TRAINING_FIRST_EXPERIMENTS.md): an update with third-party CPU fine-tuning runs, text-to-speech and speech-to-text options, and the first five experiments we plan.
- [docs/HOW_WE_MEASURE.md](docs/HOW_WE_MEASURE.md): the rules, tools and traps of our measurements.
- [docs/GLOSSARY.md](docs/GLOSSARY.md): plain-language meanings of the terms.

## contributing

Interested in CPU inference, quantization or low-level optimization? Reproducible benchmarks, research feedback and technical discussions are welcome. When you report a result, include your hardware, the model and quantization, the backend version, the thread count, and what else was running.

<hr>
<div align="center">
  <p>built for local intelligence.</p>
  <p><a href="https://github.com/isaiahagi">github</a> · <a href="https://x.com/IsaiahSrc">x</a> · <a href="https://isaiahboyd.xyz">portfolio</a></p>
</div>
