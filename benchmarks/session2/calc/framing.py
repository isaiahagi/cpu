"""CALCULATED framing numbers for session2/PLAN.md. Pure arithmetic, no measurements made here.
Inputs (all MEASURED by the main session, results/opprof_summary.md, results/membw_summary.md,
results/phase3_sparsity_routing.md):
  SmallThinker Q4_0, 4 threads, empty chat: weights 255 MB experts, 191 head, 99 attn, ~6 router/other
  weight-step speed 37.0 GB/s (36.3-38.0), non-weight ops ~1.04 ms/token (graph 15.77 ms - weight steps 14.73 ms)
  sustained memory read peak 41.7 GB/s at 3 threads; DDR4-3200 dual channel paper limit 51.2 GB/s
  distinct experts in k consecutive tokens (real text): 4, 6.62, 10.65, 15.88 for k=1,2,4,8 (of 32; 4 per token)
"""
HEAD, ATTN, EXP, OTH = 191.0, 99.0, 255.0, 6.0
BW = 37.0          # GB/s achieved by weight steps today
BW_PEAK = 41.7
T_OTH = 1.04       # ms per token, non-weight ops (batch 1)
def ms(b_mb, bw=BW, t_oth=T_OTH): return b_mb / bw + t_oth   # MB / (GB/s) = ms
def tps(b_mb, bw=BW, t_oth=T_OTH): return 1000.0 / ms(b_mb, bw, t_oth)

print("== A. today")
B0 = HEAD + ATTN + EXP + OTH
print(f"bytes/token {B0:.0f} MB; model {tps(B0):.1f} tok/s (measured 63-64); 64 tok/s x 545 MB = {64*545/1000:.1f} GB/s average")
print(f"ceiling at 41.7 GB/s with no other cost: {41700/545:.1f} tok/s; at paper 51.2 GB/s: {51200/545:.1f}")

print("\n== B. tok/s allowed by bytes per token (batch 1)")
print("MB/token | 37.0 GB/s + 1.04 ms | 41.7 GB/s + 1.04 ms | pure bandwidth 41.7 GB/s")
for b in (545, 500, 450, 400, 350, 330, 300, 250, 200, 150):
    print(f"{b:5d}    | {tps(b):6.1f}              | {tps(b,BW_PEAK):6.1f}              | {41700/b:6.1f}")
need = (1000/100 - T_OTH) * BW
print(f"100 tok/s needs <= {need:.0f} MB/token at 37.0 GB/s; <= {(10-T_OTH)*BW_PEAK:.0f} MB at 41.7 GB/s; with zero other cost <= {41.7*10:.0f} MB")

print("\n== C. dense models, tok/s ceiling = 37 GB/s / file")
for name, gb in (("Qwen3-0.6B Q4_0 (~0.38 GB, CLAIMED size)",0.38),("1B Q4 0.65GB",0.65),("Qwen3.5-2B Q4_K_M",1.28),("Bonsai-2 2B ternary 0.547GB",0.547),("DeepSeek-R1-1.5B",1.12)):
    print(f"{name:45s} {37/gb:6.1f}  ({41.7/gb:6.1f} at 41.7)")
print("Bonsai-2 2B measured 48.3 tok/s => effective", round(48.3*0.5467,1), "GB/s (kernel-limited, 71% of 37, 63% of 41.7)")

print("\n== D. several tokens per weight read, SmallThinker (MoE: experts grow, head+attn read once)")
D = {1:4.0, 2:6.62, 4:10.65, 8:15.88}      # measured on real text
Dind = {k: 32*(1-(28/32)**k) for k in D}   # independent routing
print("k | experts(real) MB | step MB real | MB per token if all accepted | ceiling tok/s if all accepted (other ops x(1+0.5(k-1)))")
for k in D:
    e = EXP*D[k]/4
    b = HEAD + ATTN + OTH + e
    t_oth = T_OTH*(1+0.5*(k-1))
    t = b/BW + t_oth
    print(f"{k} | {e:6.0f}          | {b:6.0f}       | {b/k:6.0f}                       | {k*1000/t:6.1f}   (independent routing step {HEAD+ATTN+OTH+EXP*Dind[k]/4:.0f} MB)")
print("\nneeded tokens per step E(k) for 100 tok/s, and acceptance a (chain, E=(1-a^k)/(1-a))")
for k in (2,4,8):
    e = EXP*D[k]/4; b = HEAD+ATTN+OTH+e; t = b/BW + T_OTH*(1+0.5*(k-1))
    Eneed = 0.1*t
    lo,hi=0.0,1.0
    f=lambda a: (1-a**k)/(1-a) if a<1 else k
    for _ in range(60):
        m=(lo+hi)/2
        if f(m) < Eneed: lo=m
        else: hi=m
    print(f"k={k}: step {t:5.1f} ms -> need E>={Eneed:.2f} of max {k}; needs acceptance per drafted token a>={hi:.2f}" if Eneed<=k else f"k={k}: need E={Eneed:.2f} > k, impossible")
print("\nbreak-even acceptance vs plain decode (64 tok/s) ignoring draft cost:")
for k in (2,4,8):
    e = EXP*D[k]/4; b = HEAD+ATTN+OTH+e; t = b/BW + T_OTH*(1+0.5*(k-1))
    Eneed = t/ (1000/tps(B0))
    lo,hi=0.0,1.0
    f=lambda a: (1-a**k)/(1-a)
    for _ in range(60):
        m=(lo+hi)/2
        if f(m) < Eneed: lo=m
        else: hi=m
    print(f"k={k}: E>={Eneed:.2f}, a>={hi:.2f}")

print("\n== E. levers on the bytes (all CALCULATED upper bounds, batch 1, empty chat)")
def row(name, b, bw=BW, t_oth=T_OTH): print(f"{name:62s} {b:5.0f} MB -> {tps(b,bw,t_oth):6.1f} tok/s  ({tps(b,bw,t_oth)/tps(B0)*100-100:+5.0f}% vs model of today)")
row("today", B0)
row("head Q6_K -> Q5_K (measured KL moves, see phase3_head_kld)", B0-31)
row("head Q6_K -> Q4_K", B0-60)
row("head 2-bit proxy (76 MB) + exact rescore of ~64 rows", B0-HEAD+76+0.1)
row("head SVD/preview r=192 int4 (~15 MB) + exact rescore 2k rows (2.6 MB)", B0-HEAD+15+2.6)
row("head cluster MIPS (1.5 MB centroids + 5% rows 9.5 MB)", B0-HEAD+11)
row("experts top-4 -> top-3 (no head change)", B0-EXP/4)
row("experts top-4 -> top-2", B0-EXP/2)
row("exact ReGLU skip, stock repacked layout: up 8-groups 33% + down blocks 11%", B0-(0.33*85+0.11*85))
row("exact ReGLU skip, row-granular up only (0.76 x 85)", B0-0.76*85)
row("up+down skip, relayout, upper bound (0.76 x 170)", B0-0.76*170)
row("gate+up+down skip with perfect predictor (0.76 x 255)", B0-0.76*255)
row("attention weights Q4_0 -> 3.5 bit (lossy)", B0-99*(1-3.5/4.5))
row("experts Q4_0 -> 3.5 bit (lossy, kernel speed unknown)", B0-EXP*(1-3.5/4.5))
print("\ncombos:")
row("head preview (-180) + row-granular up skip (-65)", B0-180-65)
row("head preview (-180) + gate-predicted FFN skip (-0.6 x 255 realised)", B0-180-0.6*255)
row("same + memory 41.7 GB/s (wall of today's DIMMs)", B0-180-0.6*255, BW_PEAK)
row("same + DDR4-3600/FCLK1800 (+12.5% = 46.9 GB/s)", B0-180-0.6*255, BW_PEAK*1.125)
row("only memory tuning to 46.9 GB/s", B0, 37.0*1.125)
print("\nother-op fusion: eliminate all 1.04 ms:", f"{1000/(B0/BW):.1f} tok/s at today's bytes;  at 300 MB: {1000/(300/BW):.1f} vs {tps(300):.1f}")
print("\nL3 trick bound: 16 MB L3 pinned of", B0, "MB =", f"{16/B0*100:.1f}% of bytes")
