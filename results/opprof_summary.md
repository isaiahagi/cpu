
### smallthinker-4b-a0.6b-q4_0 (fa_auto, threads 4): ms per decode token by operation bucket (mean over 3 launches)

| bucket | d=0 wall ms | d=2048 wall ms | d=8192 wall ms | Δ(max depth − 0) ms | share of Δ | GB/s @d0 | GB/s @max | bytes MB @max | wait ms @max | thread imbalance ms @max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FLASH_ATTN_EXT | 0.36 | 10.02 | 40.88 | +40.52 | 99% | 23.3 | 6.8 | 277 | 0.02 | 0.00 |
| MUL_MAT_ID | 6.71 | 6.76 | 6.97 | +0.27 | 1% | 38.0 | 36.5 | 255 | 0.22 | 0.02 |
| MUL_MAT_weights_output | 5.13 | 5.19 | 5.22 | +0.09 | 0% | 37.3 | 36.7 | 191 | 0.00 | 0.00 |
| MUL_MAT_weights_attn | 2.69 | 2.90 | 2.73 | +0.04 | 0% | 36.8 | 36.3 | 99 | 0.14 | 0.01 |
| MUL_MAT_weights_ffn | 0.20 | 0.22 | 0.23 | +0.02 | 0% | 30.9 | 27.6 | 6 | 0.02 | 0.00 |
| ADD | 0.16 | 0.16 | 0.17 | +0.02 | 0% | nan | nan | 0 | 0.12 | 0.12 |
| ROPE | 0.11 | 0.12 | 0.15 | +0.04 | 0% | nan | nan | 0 | 0.04 | 0.03 |
| RMS_NORM | 0.13 | 0.13 | 0.14 | +0.01 | 0% | nan | nan | 0 | 0.09 | 0.11 |
| GET_ROWS | 0.03 | 0.03 | 0.10 | +0.07 | 0% | nan | nan | 0 | 0.07 | 0.08 |
| MUL | 0.06 | 0.06 | 0.06 | +0.01 | 0% | nan | nan | 0 | 0.02 | 0.00 |
| GLU | 0.05 | 0.05 | 0.05 | +0.00 | 0% | nan | nan | 0 | 0.02 | 0.00 |
| SET_ROWS | 0.04 | 0.04 | 0.04 | +0.01 | 0% | nan | nan | 0 | 0.03 | 0.02 |
| **graph total (thread 0)** | 15.77 | 25.78 | 56.88 | +41.11 | 100% | | | | | |
| llama-bench tok/s -> ms/token | 16.01 | 26.03 | 56.82 | | | | | | | |

### llama3.2-3b-q4km (fa_auto, threads 5): ms per decode token by operation bucket (mean over 3 launches)

| bucket | d=0 wall ms | d=2048 wall ms | Δ(max depth − 0) ms | share of Δ | GB/s @d0 | GB/s @max | bytes MB @max | wait ms @max | thread imbalance ms @max |
|---|---|---|---|---|---|---|---|---|---|---|
| MUL_MAT_weights_ffn | 33.61 | 35.24 | +1.63 | 5% | 38.1 | 36.3 | 1280 | 0.90 | 0.30 |
| FLASH_ATTN_EXT | 0.81 | 32.67 | +31.86 | 92% | 36.2 | 8.1 | 264 | 0.03 | 0.01 |
| MUL_MAT_weights_attn | 11.04 | 11.79 | +0.74 | 2% | 36.9 | 34.6 | 408 | 0.51 | 0.14 |
| MUL_MAT_weights_other | 8.43 | 8.76 | +0.33 | 1% | 38.3 | 36.9 | 323 | 0.00 | 0.00 |
| RMS_NORM | 0.20 | 0.21 | +0.01 | 0% | nan | nan | 0 | 0.15 | 0.17 |
| ROPE | 0.15 | 0.18 | +0.03 | 0% | nan | nan | 0 | 0.05 | 0.04 |
| ADD | 0.12 | 0.16 | +0.04 | 0% | nan | nan | 0 | 0.11 | 0.10 |
| GLU | 0.13 | 0.15 | +0.02 | 0% | nan | nan | 0 | 0.11 | 0.12 |
| SET_ROWS | 0.05 | 0.06 | +0.02 | 0% | nan | nan | 0 | 0.04 | 0.03 |
| GET_ROWS | 0.01 | 0.01 | +0.00 | 0% | nan | nan | 0 | 0.01 | 0.01 |
| **graph total (thread 0)** | 54.55 | 89.24 | +34.69 | 100% | | | | | |
| llama-bench tok/s -> ms/token | 54.76 | 88.63 | | | | | | | |

### qwen3.5-2b-q4km (fa_auto, threads 4): ms per decode token by operation bucket (mean over 3 launches)

| bucket | d=0 wall ms | d=2048 wall ms | Δ(max depth − 0) ms | share of Δ | GB/s @d0 | GB/s @max | bytes MB @max | wait ms @max | thread imbalance ms @max |
|---|---|---|---|---|---|---|---|---|---|---|
| MUL_MAT_weights_ffn | 15.56 | 16.32 | +0.76 | 21% | 35.3 | 33.6 | 549 | 0.41 | 0.11 |
| MUL_MAT_weights_other | 13.01 | 12.83 | -0.18 | -5% | 36.2 | 36.7 | 470 | 0.08 | 0.02 |
| MUL_MAT_weights_attn | 7.76 | 7.59 | -0.17 | -5% | 32.0 | 32.8 | 249 | 0.21 | 0.04 |
| FLASH_ATTN_EXT | 0.10 | 3.24 | +3.14 | 86% | 31.7 | 8.7 | 28 | 0.00 | 0.00 |
| GATED_DELTA_NET | 1.07 | 1.18 | +0.11 | 3% | nan | nan | 0 | 0.06 | 0.03 |
| CPY | 0.59 | 0.53 | -0.06 | -2% | nan | nan | 0 | 0.09 | 0.02 |
| RMS_NORM | 0.22 | 0.23 | +0.01 | 0% | nan | nan | 0 | 0.12 | 0.11 |
| UNARY | 0.13 | 0.13 | +0.01 | 0% | nan | nan | 0 | 0.09 | 0.08 |
| CONCAT | 0.12 | 0.12 | +0.01 | 0% | nan | nan | 0 | 0.02 | 0.01 |
| GLU | 0.08 | 0.09 | +0.01 | 0% | nan | nan | 0 | 0.06 | 0.07 |
| ADD | 0.08 | 0.08 | +0.00 | 0% | nan | nan | 0 | 0.05 | 0.04 |
| SSM_CONV | 0.08 | 0.08 | +0.00 | 0% | nan | nan | 0 | 0.01 | 0.00 |
| **graph total (thread 0)** | 38.96 | 42.60 | +3.64 | 100% | | | | | |
| llama-bench tok/s -> ms/token | 39.26 | 42.88 | | | | | | | |

### smallthinker-4b-a0.6b-q4_0 (fa0, threads 4): ms per decode token by operation bucket (mean over 3 launches)

| bucket | d=0 wall ms | d=2048 wall ms | Δ(max depth − 0) ms | share of Δ | GB/s @d0 | GB/s @max | bytes MB @max | wait ms @max | thread imbalance ms @max |
|---|---|---|---|---|---|---|---|---|---|---|
| MUL_MAT_ID | 6.77 | 6.68 | -0.09 | -2% | 37.6 | 38.1 | 255 | 0.23 | 0.03 |
| MUL_MAT_weights_output | 5.19 | 5.15 | -0.05 | -1% | 36.9 | 37.2 | 191 | 0.00 | 0.00 |
| MUL_MAT_weights_attn | 2.71 | 2.68 | -0.03 | -1% | 36.6 | 36.9 | 99 | 0.14 | 0.01 |
| MUL_MAT_KQ(kv-cache K) | 0.33 | 2.37 | +2.04 | 46% | 12.8 | 16.0 | 38 | 0.04 | 0.00 |
| MUL_MAT_KQV(kv-cache V) | 0.25 | 1.97 | +1.71 | 39% | 16.5 | 19.2 | 38 | 0.10 | 0.05 |
| SOFT_MAX | 0.18 | 0.92 | +0.74 | 17% | nan | nan | 0 | 0.68 | 0.90 |
| MUL_MAT_weights_ffn | 0.20 | 0.20 | +0.00 | 0% | 31.6 | 31.3 | 6 | 0.02 | 0.00 |
| ADD | 0.15 | 0.15 | -0.01 | -0% | nan | nan | 0 | 0.10 | 0.09 |
| RMS_NORM | 0.13 | 0.13 | +0.00 | 0% | nan | nan | 0 | 0.09 | 0.10 |
| ROPE | 0.11 | 0.12 | +0.01 | 0% | nan | nan | 0 | 0.04 | 0.03 |
| SET_ROWS | 0.08 | 0.11 | +0.03 | 1% | nan | nan | 0 | 0.04 | 0.00 |
| GET_ROWS | 0.03 | 0.10 | +0.07 | 2% | nan | nan | 0 | 0.07 | 0.08 |
| **graph total (thread 0)** | 16.37 | 20.81 | +4.44 | 100% | | | | | |
| llama-bench tok/s -> ms/token | 16.62 | 21.07 | | | | | | | |
