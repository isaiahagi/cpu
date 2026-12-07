# Glossary

Plain-language meanings of the words used in the papers and results.

| Word | Meaning |
|---|---|
| **token** | A piece of text, about three quarters of a word. Models read and write tokens. |
| **tokens per second (tok/s)** | How many tokens the model writes each second. People read at about 5 tokens per second, so 40 to 50 is roughly 8 to 10 times faster than reading. |
| **decode** | Writing the answer one token at a time. This is the main speed we measure. (Reading the prompt is "prefill"; we measure that too, but less.) |
| **context / chat length** | How much earlier text the model has in view. "2048 tokens of context" is about 1500 words. |
| **weights** | The numbers inside the model that were learned in training. Their total size is the size of the model file. |
| **memory bandwidth** | How many gigabytes per second the processor can read from RAM. Writing one token means reading the weights it needs, so this sets the speed ceiling. |
| **quantization (4-bit, Q4_K_M, ...)** | Storing each weight with fewer bits so the file is smaller and faster to read. Fewer bits can cost quality. |
| **dense model** | A model that uses all of its weights for every token. |
| **mixture of experts (MoE)** | A model made of many small expert blocks. For each token it uses only a few of them (SmallThinker uses 4 of 32), so it reads far fewer bytes per token than its file size suggests. |
| **active weights** | The weights actually read for one token. In "4B-A0.6B", 4B is the total and 0.6B is the active part. |
| **ternary model** | A model whose weights are only -1, 0 or +1, stored in about 2 bits. |
| **attention** | The step where the model looks back at all earlier tokens. It gets slower as the chat gets longer. |
| **KV cache** | The memory where the model keeps what it needs from earlier tokens for the attention step. |
| **grouped-query attention (GQA)** | Several query heads share one stored key and value head, which makes the KV cache smaller. SmallThinker has 12 query heads sharing 2. |
| **sharing ratio** | How many query heads share one stored key and value head (6 in SmallThinker, 3 in Llama 3.2 3B). The more heads share, the more repeated reading the old attention code did. |
| **flash attention** | A way to do the attention step as one combined operation. In llama.cpp on this CPU it was slower than doing it in three steps at long context for the models we tried, and a little faster with an empty chat. |
| **kernel** | The small, heavily optimized program that does one operation (for example attention) on the processor. |
| **prefetch** | Asking the processor to start loading the next piece of data from memory while it still works on the current piece, so it does not have to wait. |
| **thread** | One worker running in parallel. On this 16-thread processor the fastest models we tested ran fastest with 4 to 8 threads (more is not better, because memory speed is the limit). |
| **llama.cpp** | The open program we use to run models on the CPU. |
| **GGUF** | The file format llama.cpp reads. |
| **GB and GiB** | A GB is 1,000,000,000 bytes; a GiB is 1,073,741,824 bytes (7 percent more). File sizes on Hugging Face are in GB, and Windows shows memory in GiB, so we write both where they are compared (a 21.3 GB file is 19.8 GiB). |
| **UD-IQ1_S, IQ2_XXS, Q4_K_M, Q2_0 (file names)** | Names of storage formats that give each weight a few bits. The smaller the number in the name, the smaller the file and the more the model is compressed; "UD" is Unsloth's prefix for its own mix of formats. We did not inspect the bit mix inside the UD files. |
| **lookup table (in a model)** | A big table of numbers that the model only reads one row from for each token, instead of using all of it. Qwen4-35B-A3B and Gemma-4-E2B have one (from their model cards). |
| **Vulkan** | A way for programs to use a graphics chip. Ollama can use it to run a model on the integrated graphics chip. |
| **speculative decoding** | Guessing several tokens ahead cheaply and checking all the guesses at once. The checked text is the same as normal decoding apart from rounding. |
| **perplexity** | How surprised a model is by a text. Lower is better. |
| **KL divergence** | How far one model's next-word probabilities are from another's (0 means identical). We use it to see if a change alters the answers. |
| **top word agreement** | How often two versions of a model pick the same most likely next word. |
| **noise level (of the answers)** | How far a model's answers move when only the order of the arithmetic changes (for example when the number of threads changes). A change that moves the answers no more than that is "inside the noise level"; this test cannot tell it from a harmless change. |
| **blocked, randomized test** | A timing test where each setting is run in every block in a random order, so slow drifts do not favour one setting. |
| **Welch interval** | A range that probably contains the true difference between two groups of measurements. If it does not contain zero, the difference is probably real. |
| **rank test (exact Mann-Whitney)** | A check of whether one group of measurements is systematically higher than another, using only their order. |
| **MEASURED / CALCULATED / CLAIMED** | We ran it / arithmetic from measured numbers / someone else says so and we did not check. |
