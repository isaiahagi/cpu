<div align="center">
  <h1>cpu</h1>
  <p><strong>fast local intelligence. no dedicated gpu required.</strong></p>
  <p>open research into high-performance, cpu-only llm inference.</p>
  <img alt="Research phase 1" src="https://img.shields.io/badge/research-phase%201-blue?style=flat-square">
  <img alt="CPU only" src="https://img.shields.io/badge/inference-CPU%20only-555555?style=flat-square">
  <img alt="Peak generation speed 60.5 tokens per second" src="https://img.shields.io/badge/peak-60.5%20tok%2Fs-238636?style=flat-square">
  <p><a href="#research">research</a> · <a href="#benchmarks">benchmarks</a> · <a href="#hardware">hardware</a> · <a href="#roadmap">roadmap</a></p>
</div><hr><h2>research</h2>
<p><code>cpu</code> is an independent research project investigating how capable local language models can achieve high generation speeds on ordinary consumer processors.</p>
<p>Our initial target is sustained generation at <strong>40–50 tokens/sec</strong> with 2–4 GB model weights, without substantially sacrificing reasoning, coding or instruction-following quality.</p>
<p>We investigate memory bandwidth, sparse activation, mixture-of-experts architectures, ternary weights, CPU kernels and speculative decoding.</p><h2>benchmarks</h2>
<div align="center">
  <h1>60.5 tok/s</h1>
  <p>SmallThinker-4B-A0.6B · 4 CPU threads · CPU-only</p>
</div>
<table>
  <thead><tr><th>Model</th><th>Architecture</th><th>Threads</th><th>Peak tok/s</th></tr></thead>
  <tbody>
    <tr><td>SmallThinker-4B-A0.6B</td><td>MoE</td><td>4</td><td><strong>60.5</strong></td></tr>
    <tr><td>Ternary-Bonsai-2 2B</td><td>Ternary</td><td>8</td><td>39.2</td></tr>
    <tr><td>Qwen3.5-2B</td><td>Dense</td><td>4</td><td>22.6</td></tr>
    <tr><td>Ternary-Bonsai-2 4B</td><td>Ternary</td><td>8</td><td>19.6</td></tr>
    <tr><td>Llama-3.2-3B</td><td>Dense</td><td>5</td><td>18.4</td></tr>
    <tr><td>Qwen3-4B-Instruct</td><td>Dense</td><td>6</td><td>12.2</td></tr>
    <tr><td>Qwen3.5-4B</td><td>Dense</td><td>6</td><td>9.2</td></tr>
    <tr><td>BitNet 2B4T</td><td>Ternary</td><td>Pending</td><td>Pending</td></tr>
  </tbody>
</table>
<p><sub>Preliminary peak decode speeds from the thread sweep, not sustained long-context results. All measurements use existing models and llama.cpp without custom inference optimizations. Quality evaluations and verification of the target weight-size constraint are pending.</sub></p><h2>hardware</h2>
<table>
  <tbody>
    <tr><td><strong>Processor</strong></td><td>AMD Ryzen 7 5700G (8 cores / 16 threads)</td></tr>
    <tr><td><strong>Memory</strong></td><td>16 GB DDR4-3200, dual channel</td></tr>
    <tr><td><strong>Acceleration</strong></td><td>CPU only; no GPU offload</td></tr>
    <tr><td><strong>Inference backend</strong></td><td><a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> b13024, AVX2</td></tr>
    <tr><td><strong>Operating system</strong></td><td>Windows</td></tr>
  </tbody>
</table><h3>memory bandwidth</h3>
<table>
  <thead><tr><th>Threads</th><th>Measured read bandwidth</th></tr></thead>
  <tbody><tr><td>3</td><td><strong>41.7 GB/s</strong></td></tr><tr><td>8</td><td>25.3 GB/s</td></tr><tr><td>16</td><td>~23 GB/s</td></tr></tbody>
</table>
<p>Initial microbenchmarks show that more threads do not necessarily deliver higher memory bandwidth. The cause of this behavior remains under investigation.</p><h2>roadmap</h2>
<table>
  <thead><tr><th>Phase</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td>Literature review and research hypotheses</td><td>Complete</td></tr>
    <tr><td>Hardware and memory bandwidth measurements</td><td>Complete</td></tr>
    <tr><td>Baseline model speed benchmarks</td><td>In progress</td></tr>
    <tr><td>Quality evaluation (GSM8K, HumanEval, IFEval)</td><td>Pending</td></tr>
    <tr><td>Hypothesis validation and original optimizations</td><td>Planned</td></tr>
    <tr><td>Reproducible cross-hardware evaluation</td><td>Planned</td></tr>
  </tbody>
</table><h2>papers</h2>
<p>Plain-language write-ups of what we measured so far. Licensed CC BY 4.0, see <a href="LICENSE-PAPERS.md">LICENSE-PAPERS.md</a>.</p>
<ol>
  <li><a href="papers/01-memory-bandwidth-limits.md">Why small AI models are slow on ordinary CPUs: a memory bandwidth study</a></li>
  <li><a href="papers/02-eight-model-benchmark.md">Speed, memory use, and accuracy of eight small language models on a Ryzen 7 5700G</a></li>
  <li><a href="papers/03-context-slowdown-profiling.md">Where does the time go when a language model reads a long context? Per-operation timing on a CPU</a></li>
  <li><a href="papers/04-flash-attention-off-speedup.md">A setting that speeds up long context on a CPU: turning flash attention off</a></li>
</ol>
<p>Scripts are in <a href="benchmarks">benchmarks</a>, the timing patch is in <a href="patches">patches</a>, and all raw and summary results are in <a href="results">results</a>.</p><h2>documentation</h2>
<p><a href="RESEARCH.md">RESEARCH.md</a> — literature review, mathematical limitations and experimental hypotheses.</p>
<p>BENCHMARKS.md — detailed benchmark methodology and results (in progress).</p><h2>contributing</h2>
<p>Interested in CPU inference, quantization or low-level optimization? Reproducible benchmarks, research feedback and technical discussions are welcome. Include hardware specifications, model and quantization details, backend version, thread count and test conditions when reporting results.</p><hr>
<div align="center">
  <p>built for local intelligence.</p>
  <p><a href="https://github.com/isaiahagi">github</a> · <a href="https://x.com/IsaiahSrc">x</a> · <a href="https://isaiahboyd.xyz">portfolio</a></p>
</div>
