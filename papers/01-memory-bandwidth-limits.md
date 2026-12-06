# Why Small AI Models Are Slow on Ordinary CPUs: A Memory Bandwidth Study

Project: Crack the CPU
Hardware studied: AMD Ryzen 7 5700G, 16 GB DDR4-3200 memory, no graphics card used
Date: December 2026

## Abstract

We wanted to know if a small language model could write text at 40 to 50 tokens per second on a normal desktop processor. A token is a small piece of text, about three quarters of a word. Our test machine has a Ryzen 7 5700G and two sticks of DDR4-3200 memory. First we did the math. Then we measured how fast this computer can read memory. We measured about 38 to 42 gigabytes per second when we used two or three threads. A model that has to read 2 to 4 gigabytes for every token cannot reach 40 tokens per second at that rate. The most it could do is about 10 to 20 tokens per second. To reach our goal, the model has to read much less than its full size for each token, or it has to use each read for more than one token. We looked at published work on four ways to do that: fewer bits per weight, models that use only some of their weights for each token, guessing several tokens ahead, and skipping weights that are not needed. We also describe one idea we have not tested. When a model guesses several tokens ahead and also uses only some of its weights, the two tricks may get in each other's way. We show a simple calculation that explains why.

## 1. Introduction

Large language models are usually run on graphics cards. Many people do not have a good graphics card. They have a normal processor, called a CPU, and some memory. We wanted to see how fast a small model can run on that kind of computer.

Our goal was 40 to 50 tokens per second. We picked that number because it feels fast when you read it on a screen. Models that are 2 to 4 gigabytes in size are the right size for a computer with 16 GB of memory.

We did not start by building anything. We started with a question. What is the real speed limit on this computer? If the limit is far below 40 tokens per second, then no amount of clever coding will fix a plain approach, and we need a different idea.

This paper has three parts. In Section 3 we show the math. In Section 4 we show what we measured. In Section 5 we describe what other researchers have found about ways around the limit.

## 2. Background

### 2.1 What happens when a model writes one token

A language model is a large pile of numbers called weights. To make one token, the model reads its weights, does some multiplication, and picks the next token. Then it does the whole thing again for the next token.

The important part is the reading. For each new token, nearly every weight in the model is read from memory once. The processor does only a small amount of math for each weight it reads. Because of this, the processor spends most of its time waiting for memory. We say that this kind of work is limited by memory bandwidth. Bandwidth is how many bytes per second the memory can send to the processor.

### 2.2 The size of a model

Weights are stored with a small number of bits each. A common choice is about 4.5 bits per weight. A model with 4 billion weights then takes about 2.5 gigabytes. Some models use fewer bits. Some models are trained so that most weights are only -1, 0 or 1. Those are called ternary models, and they can be stored with about 2 bits each.

### 2.3 The test computer

Our computer has a Ryzen 7 5700G with 8 cores. It has two memory sticks of 8 GB each, running at 3200 million transfers per second, one stick on each memory channel. We can work out the best possible speed of this memory:

2 channels x 8 bytes per transfer x 3200 million transfers per second = 51.2 gigabytes per second

Real computers never reach the best possible speed. We measured how close ours gets in Section 4.

## 3. The math

### 3.1 The speed limit

If the model reads B bytes for each token, and the memory can send W bytes per second, then

tokens per second is at most W divided by B

This is an upper limit. Real programs are slower.

Here is the limit for different amounts of data read per token, at two memory speeds. The 40 GB/s column is close to what we measured later in this paper (41.7 GB/s at best). We never measured 45 GB/s. It is a better case that we did not reach.

| Bytes read per token | at 40 GB/s | at 45 GB/s |
|---|---|---|
| 0.5 GB | 80 | 90 |
| 1 GB | 40 | 45 |
| 2 GB | 20 | 22 |
| 3 GB | 13 | 15 |
| 4 GB | 10 | 11 |

To reach 40 to 50 tokens per second, the model can read only about 0.8 to 1.1 GB for each token. A normal 2 GB model is too big for that if it reads all of itself every time. A 4 GB model is much too big.

### 3.2 How much we need to cut

Let R be the factor by which we must cut the data read per token. For a model of size S, a target of T tokens per second, and memory speed W,

R = (T x S) / W

For a 3 GB model, a target of 40 tokens per second, and W = 45 GB/s, R is about 2.7. We need to cut the reading by more than half. For a 4 GB model and a target of 50, R is about 4.4. With the 41.7 GB/s we really measured, these become about 2.9 and 4.8.

### 3.3 Guessing ahead

One known trick is called speculative decoding. A cheap guesser proposes several tokens. The big model then checks all of them in one pass. If the guesses are right, we get several tokens for one read of the weights.

Leviathan, Kalman and Matias (2023) gave a formula for how many tokens we get. Let a be the chance that each guessed token is accepted, and let k be the number of guesses. The expected number of tokens per big-model pass is

E = (1 - a^(k+1)) / (1 - a)

If a = 0.8 and k = 4, E is about 3.4. But the guesser also costs time. Let c be the cost of one guess compared with one normal token, and let v be the cost of the checking pass compared with one normal token. The speedup is

E / (k x c + v)

We chose example numbers to see how this works. We assumed v = 1.12 for k = 4. That is a made-up value, not a measurement.

| a (chance a guess is accepted) | c = 0.02 | c = 0.10 | c = 0.25 |
|---|---|---|---|
| 0.7 | 2.3 | 1.8 | 1.3 |
| 0.8 | 2.8 | 2.2 | 1.6 |
| 0.9 | 3.4 | 2.7 | 1.9 |

The lesson is that the guesser has to be very cheap. If one guess costs a quarter of a real token, most of the gain is gone.

### 3.4 A fair comparison

Many papers show speedups compared with a model stored in 16 bits. That is not a fair test for our goal, because we would never run a 16-bit model on this computer. The fair test compares the number of bytes read for each accepted token, against the best plain model of the same quality.

Take a 4-bit model as the plain case and call its cost 1.0. Suppose we keep an 8-bit model and make guesses using only 2 of its bits. With a = 0.9 and k = 4, we calculate 0.98 bytes per token. That is almost the same as the plain 4-bit model. With a = 0.8 it is 1.19, which is worse. So guessing from a high-precision copy is not a clear win against a good 4-bit model unless the guesses are right very often.

## 4. What we measured

### 4.1 How we measured

We wrote a small C program called membw. It reads a large block of memory using 256-bit vector instructions and counts how many bytes per second it gets. We used a 1 GiB block, 20 timed passes after 3 warm-up passes, and we placed each thread on its own core for up to 8 threads. At 12 and 16 threads, two threads had to share a core. We ran the whole test three times.

### 4.2 Results

The table shows reading speed in GB/s. Each number is the average of three runs.

| Threads | Read speed (GB/s) |
|---|---|
| 1 | 31.1 |
| 2 | 38.2 |
| 3 | 37.6 |
| 4 | 33.8 |
| 6 | 28.0 |
| 8 | 25.2 |
| 16 | 23.3 |

We then ran a 60 second test with 3 threads. The three launches of the shorter test gave 37.6 GB/s at 3 threads, so the 60 second run was about 10 percent higher, and we do not know why. The average of the 60 second run was 41.7 GB/s and the lowest second was 38.4 GB/s. There was no slow drop over time. This is about 81 percent of the best possible 51.2 GB/s.

### 4.3 A surprise

The speed went down when we used more threads. We did not expect this. We tried different ways of splitting the memory between threads, different starting offsets, and several streams per thread. The pattern stayed the same, so it is not a simple mistake in how we split the work.

Later we ran a real language model program called llama.cpp. With 5 threads it read about 31 to 37 GB/s of weights from a 2 GB model (we worked this out from its speed and the file size). Different tests gave 15.3 to 18.4 tokens per second for the same setting, which is where the range comes from. That is more than our own test got with 5 threads (29 GB/s). So the drop in our test does not show a limit for real programs. We do not know the cause. We can only say that about 41.7 GB/s is the best number we have seen, and we use it as our speed limit.

## 5. Ways around the limit

We read papers and checked some of their numbers ourselves. Not every number we read could be rechecked, so this section only uses results we confirmed in the papers.

**Using fewer weights per token.** A mixture-of-experts model has many small expert blocks and uses only a few for each token. The SmallThinker paper (arXiv:2507.20984) describes a model with 4 billion weights. Its name says it uses about 0.6 billion of them for each token. The paper reports 108 tokens per second on an Intel i9-14900K computer with Q4_0 weights. The paper does not say what memory that computer used, so we cannot compare the number directly with ours. We measured this model on our own computer in a separate paper.

**Storing facts in tables.** The Engram paper (arXiv:2601.07372) adds a large lookup table to a model. A lookup reads only a few rows of a table per token, so it costs very little bandwidth. At equal total size and equal compute the paper reports a score of 60.4 on the MMLU test, compared with 57.4 for the same model without the table. This was tested on large models and graphics cards, not on small models on CPUs.

**Skipping weights that are not needed.** Some weights are multiplied by zero or by tiny numbers. The SpQt paper (arXiv:2511.04477) points out a problem. Weights are stored in blocks, and a block can only be skipped if every number in it is skippable. For a model with blocks of 256 numbers, they report that only 0.18 to 0.28 percent of the bytes could be skipped even when half of the activations were zero. They fix this by changing how the blocks are laid out. They tested it on graphics processors, not CPUs.

**Guessing from a cheaper copy.** The ML-SpecQD paper (arXiv:2503.13565) used a copy of the same model stored with fewer bits as the guesser. It reports a speedup of 1.86 times for question answering and 2.03 times for code. The big model there was stored in 16 bits, and the computer had a measured read speed of 104 GB/s. As we showed in Section 3.4, a speedup against a 16-bit model does not tell us what happens against a 4-bit model.

**Compressing weights without loss.** If weights could be compressed, fewer bytes would need to be read. The ZipNN paper (arXiv:2411.05239) reports that GGUF quantized models did not compress at all. Also, unpacking the compressed data has to be faster than the memory, which is hard on a CPU.

## 6. An idea we have not tested

Mixture-of-experts and guessing ahead both help, so it is tempting to use them together. We think they may work against each other.

When the model checks k guessed tokens in one pass, each token may pick different experts. The pass must read the experts for all of them. If the model uses 4 of 32 experts per token and the picks are random, the expected amount of expert data read grows quickly:

| Tokens checked together | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Relative bytes read | 1.0 | 1.6 | 2.1 | 2.6 | 3.4 | 4.0 |

This used an example where 30 percent of the bytes are shared by every token (for example the attention weights) and 70 percent are experts. We made up those shares. Real models pick experts that overlap from one token to the next, so real numbers should be smaller. We did not measure the overlap. If it is high, the problem is small. If it is low, checking 4 tokens could cost more than 2.5 times as much as checking one, and the gain from guessing could be gone.

The same thing can happen with skipping weights. If each token skips a different half of the weights, then a group of four tokens may need almost all of them.

We have not tested this. It is a claim from arithmetic only. A test would record which experts each token picks on real text and count how many are different across a group of 4 tokens.

## 7. Limits of this study

- We used one computer and one operating system (Windows 11).
- Our bandwidth test showed a decline with more threads that we cannot explain.
- The numbers in Section 3.3 and Section 6 use made-up example values for some inputs. They show how the pieces fit together. They are not measurements.
- We did not train or change any model.

## 8. Conclusion

On our computer the memory can deliver about 38 to 42 GB/s. At that speed a 2 to 4 GB model cannot reach 40 tokens per second if it reads all of itself for every token. A model needs to read about 1 GB or less per token to get there. The published ideas that look most useful are models that use few of their weights per token, guessing ahead with a very cheap guesser, and skipping weights. They may interact in ways that reduce the gain, and the interaction is worth measuring.

## References

1. Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding. 2023. arXiv:2211.17192.
2. SmallThinker paper. arXiv:2507.20984.
3. Engram paper (DeepSeek). arXiv:2601.07372.
4. SpQt: Practical activation sparsity for quantized LLMs on personal devices. arXiv:2511.04477.
5. ML-SpecQD paper. arXiv:2503.13565.
6. ZipNN paper. arXiv:2411.05239.
7. llama.cpp, release b13024. https://github.com/ggml-org/llama.cpp
