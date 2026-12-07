### Phase 3: how many SmallThinker expert neurons are switched off, and how alike are neighbouring tokens' experts (measured)

Tool: `benchmarks/phase3/sparsity_meter.cpp`. It runs the unmodified self-built llama.cpp b13024 over real text and reads, through llama.cpp's per-operation callback, the values inside the model. It changes nothing in the model. Model: SmallThinker-4B-A0.6B Q4_0. Text: 12288 tokens from a mix of GSM8K questions and answers, IFEval prompts, HumanEval code and our own documents, processed in 24 independent 512-token pieces. Raw output: `results/raw/phase3_sparsity_smallthinker.txt`.

**Switched-off neurons.** Every expert in SmallThinker has a ReLU gate (a "ReGLU" layer). A neuron whose gate value is zero or below contributes exactly zero, so in principle its weights need not be read. `share_gate_le0` is the share of such neurons among the 768 neurons of each of the 4 experts used per token. The two block columns say how often a whole group of 32 (or 8) neighbouring neurons is switched off together.

**Expert reuse.** For every window of k neighbouring tokens (inside one 512-token piece) we count how many different experts the window uses in one layer, and how many of the 4 experts two neighbouring tokens share. By chance two tokens would share 4 x 4 / 32 = 0.5 experts, and k tokens would use 32 x (1 - (28/32)^k) different experts (7.5, 13.2 and 21.0 for k = 2, 4, 8).

~~~
SPARSITY_METER_RESULT
pieces 24, tokens 12288, layers 32, experts used per token 4, neurons per expert 768
layer, share_gate_le0, share_32blocks_all0, share_8blocks_all0
0, 0.9798, 0.81737, 0.92145
1, 0.9705, 0.63602, 0.84193
2, 0.9383, 0.37907, 0.70589
3, 0.8670, 0.17944, 0.50753
4, 0.8423, 0.14389, 0.46542
5, 0.8533, 0.19524, 0.49082
6, 0.8401, 0.16356, 0.45809
7, 0.8094, 0.10623, 0.37675
8, 0.8279, 0.11849, 0.40772
9, 0.8037, 0.07663, 0.34849
10, 0.7142, 0.03054, 0.22984
11, 0.6836, 0.01494, 0.17680
12, 0.5975, 0.00495, 0.11406
13, 0.6332, 0.00648, 0.11499
14, 0.6333, 0.00518, 0.10971
15, 0.5852, 0.00581, 0.09385
16, 0.6356, 0.00613, 0.11906
17, 0.6327, 0.00710, 0.11944
18, 0.6891, 0.02156, 0.18447
19, 0.6898, 0.02108, 0.18617
20, 0.6617, 0.01924, 0.17697
21, 0.6730, 0.02406, 0.18764
22, 0.7432, 0.04302, 0.24998
23, 0.7494, 0.06002, 0.27166
24, 0.7990, 0.07324, 0.34112
25, 0.7769, 0.05894, 0.30608
26, 0.8054, 0.07283, 0.34765
27, 0.8021, 0.11168, 0.38448
28, 0.8030, 0.10059, 0.37155
29, 0.7937, 0.07496, 0.35216
30, 0.7708, 0.06896, 0.33011
31, 0.6872, 0.03212, 0.23242
MEAN over layers: share_gate_le0 0.7591, share_32blocks_all0 0.11498, share_8blocks_all0 0.32888
per-token sparsity histogram (20 bins from 0 to 1, count of token x layer): 0 0 0 0 0 0 2 93 742 4137 13001 25971 36980 44290 46762 51623 57603 47737 24452 27559 
distinct experts in 2 consecutive tokens: mean over layers 6.620 (one token uses 4)
distinct experts in 4 consecutive tokens: mean over layers 10.648 (one token uses 4)
distinct experts in 8 consecutive tokens: mean over layers 15.884 (one token uses 4)
experts shared by two neighbouring tokens: mean 1.380 of 4

~~~

Reading the numbers (CALCULATED from the measurements above):
- On average 76 percent of the expert neurons are off. The SmallThinker paper (arXiv 2507.20984) reports a median above 60 percent (CLAIMED, not checked by us). It is much higher in the first layers (98 percent in layer 0) than in the middle layers (about 60 percent in layers 12 to 17).
- How the weights are laid out matters for what can be skipped. The gate and up matrices have one row per neuron, so a switched-off neuron means a whole row that need not be read (the fast CPU kernel interleaves groups of 8 neurons, so skipping works in groups of 8). The down matrix has one row per output value and its 32-weight blocks run along the neuron axis, so a switched-off neuron leaves holes inside every row. For the down matrix a block can only be skipped if all 32 of its neurons are off. That happens 11 percent of the time on average (82 percent in layer 0, under 1 percent in layers 12 to 17); groups of 8 neurons are all off 33 percent of the time. The numbers in the block columns therefore describe the down matrix and the interleaved up and gate rows.
- Neighbouring tokens share 1.38 of 4 experts, almost three times the 0.5 expected by chance. Windows of 2, 4 and 8 tokens use 6.6, 10.6 and 15.9 different experts, against 7.5, 13.2 and 21.0 if routing were independent. So checking several tokens at once reads fewer new expert bytes than the independent-routing estimate: expert bytes x1.66, x2.66, x3.97 for k = 2, 4, 8.
- Bytes read per token are about 545 MB, of which 255 MB are experts (85 MB each for gate, up and down). With 76 percent of neurons off, the up matrix could skip about 0.76 x 85 = 65 MB (one row per neuron, so this is possible in principle, with the interleave limit above). Skipping the same neurons in the down matrix would save another 65 MB, but only with a layout that stores one neuron per row, and changing the layout changes which 32 weights share a quantization scale, so that part would not be exact. Together that is up to 129 MB, 24 percent of the traffic, as an upper bound; the exact part is about half of it.