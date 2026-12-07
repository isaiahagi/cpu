# session2: third-party sources, licences and attribution

Facts only, copied from session2's source and download records. **No downloaded text or code is in this package. Only token ids derived from these sources are included (kept lists); token-count tables are withheld until the owner decides.** Nothing downloaded was executed. The licences are as stated by each source (its licence file, its dataset card or its web page); they were not checked by a lawyer.

## Sources of the kept lists v1 and v2 (`results/raw/session2_prune/keep_*.txt`, `keep2_*.txt`)

Only token ids derived from these sources are included, no text.

| source | URL | bytes | SHA256 | licence (as stated by the source) |
|---|---|---|---|---|
| Stanford Alpaca data (`alpaca_data.json`) | https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json | 22,773,992 | `2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419` | CC BY-NC 4.0 (the data; the repository code is Apache-2.0): non-commercial, attribution |
| Databricks Dolly 15k (`databricks-dolly-15k.jsonl`) | https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl | 13,085,339 | `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec` | CC BY-SA 3.0: share-alike, attribution |
| GSM8K **train** split (`train.jsonl`, openai/grade-school-math) | https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl | 4,166,206 | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` | MIT (Copyright 2021 OpenAI). Note: same task family as the main project's math test |
| Python standard library (the local Python 3.13 install) | - | - | - | local files, not downloaded for this work; PSF License Version 2 (the install's `LICENSE.txt`) |
| llama.cpp b13024 sources (the project's source tree, without the two docs that are part of the KL text) | - | - | - | local files; MIT (the source tree's `LICENSE`) |

The token counts behind these lists (`counts.json`) are withheld until the owner decides (no token-count tables are published: they are the closest thing to the NC and SA licensed chat data).

## Head predictor used by `exp_head/powerinfer_pred.py` and `union_static_pred.py` (not copied into this package)

| file | URL | bytes | SHA256 | licence |
|---|---|---|---|---|
| `model_lm_head.pt` (PowerInfer/SmallThinker-4BA0.6B-Instruct) | https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct/resolve/main/model_lm_head.pt | 78,579,669 | `8d29461f8711ea6d76a1a2e73921fda360a07fd5004b910cb94d41f05322f3ce` | Apache-2.0 (model card licence field; the file itself not separately confirmed) |

## Extra: kept list v3 without AutoMapper (`results/raw/session2_keep3_noautomapper/`)

Files: `keep3noAM_32768.txt`, `keep3noAM_49152.txt`, `keep3noAM_65536.txt`, `keep3noAM_81920.txt`, `keep3noAM_102400.txt` (token ids; the 102,400 request holds 91,349 ids, see its header line). Its token counts (`counts3_noAutoMapper.json`) are withheld like every token-count table.

**This is not the list inside the timed and tested tiered file. The exact list is withheld because one source's licence terms are unclear; 281 of 65,536 ids differ.** (Recount: same method, same file filter, order and size cap, with every AutoMapper file left out of the C# source; the selection code was first checked to reproduce the five original lists exactly. Other sizes differ by 124 ids at 32,768, 242 at 49,152 and 257 at 81,920.)

Sources of the extra (19 domains): chat (Stanford Alpaca, Databricks Dolly 15k, as above); Python standard library and llama.cpp sources (as above); source files in JavaScript, TypeScript, Java, Go, Rust, C# and shell from the 15 public repositories below; news sentences in English, French, Spanish, German, Italian, Portuguese, Dutch, Polish and Turkish from the Leipzig Corpora Collection. No GSM8K. Only numbers derived from them, no text or code.

| repository | licence (licence file in the downloaded archive) |
|---|---|
| lodash/lodash | MIT |
| expressjs/express | MIT |
| axios/axios | MIT |
| vuejs/core | MIT |
| google/gson | Apache-2.0 |
| apache/commons-lang | Apache-2.0 (with NOTICE) |
| spf13/cobra | Apache-2.0 |
| gin-gonic/gin | MIT |
| urfave/cli | MIT |
| junegunn/fzf | MIT |
| BurntSushi/ripgrep | Unlicense or MIT (dual) |
| serde-rs/serde | Apache-2.0 or MIT (dual) |
| JamesNK/Newtonsoft.Json | MIT |
| nvm-sh/nvm | MIT |
| ohmyzsh/ohmyzsh | MIT |

### Leipzig corpora: terms and attribution

Terms page: https://wortschatz.uni-leipzig.de/en/usage . The downloadable corpora are CC BY: on 2026-12-07 the session that maintains this repository read the terms page in a browser (nothing was downloaded or accepted; the page showed no gate). It says: "The data and applications provided by the project are protected by copyright. They are made available free of charge for private and scientific use under the Creative Commons licence CC BY-NC." and "The text corpora offered for download are made available under the Creative Commons licence CC BY." We rely on the second, more specific sentence. Only ids are published; counts are withheld; no text. Attribution lines (the description wording is ours):
- Leipzig Corpora Collection (2024): English news corpus based on material from 2024, 100K sentences (eng_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/eng_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): French news corpus based on material from 2024, 100K sentences (fra_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/fra_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Spanish news corpus based on material from 2024, 100K sentences (spa_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/spa_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): German news corpus based on material from 2024, 100K sentences (deu_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/deu_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Italian news corpus based on material from 2024, 100K sentences (ita_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/ita_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Portuguese news corpus based on material from 2024, 100K sentences (por_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/por_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Dutch news corpus based on material from 2024, 100K sentences (nld_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/nld_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Polish news corpus based on material from 2024, 100K sentences (pol_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/pol_news_2024_100K.tar.gz
- Leipzig Corpora Collection (2024): Turkish news corpus based on material from 2024, 100K sentences (tur_news_2024_100K). Leipzig Corpora Collection. Dataset. https://downloads.wortschatz-leipzig.de/corpora/tur_news_2024_100K.tar.gz

## AutoMapper: no ids, counts or text derived from it are published

AutoMapper/AutoMapper was one of 16 repositories downloaded for list v3. Its licence file states the Reciprocal Public License 1.5 or a commercial licence, and says that accessing the code means agreeing to these terms. That is unclear for this use, so no token ids, counts or text derived from it are in this package. Withheld: the exact v3 lists (`keep3_*.txt`), the tiered-head result files built on them (`tier_keep3_*.txt`) and their counts (`counts3.json`). The recount's console output is also left out (it holds statistics of the corpus that included AutoMapper).

[Added after an independent review (2026-12-07):] The measurements of the tiered file are published (`results/session2_tier.md`, `results/raw/session2_tier/`: speed, KL logs, generated texts, and the offline prediction `offline_pplpos.txt` for the scored positions). That file's kept list is `keep3_65536`, counted with AutoMapper included; the list itself, its ids and its counts are not in this package.

## Build-time download (not approved)

b13024's cmake default `LLAMA_USE_PREBUILT_UI=ON` downloaded a prebuilt web UI archive (`dist.tar.gz`, 2,723,948 bytes, SHA256 `80b427eba4bd274988be848664c2adec1a5d135d51eab5a4db28e09f3dd4b0be`, from the Hugging Face bucket ggml-org/llama-ui) during the session2 builds before 02:52. It was embedded only in those builds' `llama-server.exe` and never served (all server runs used `--no-webui`). Licence not checked. Builds published here set `-DLLAMA_USE_PREBUILT_UI=OFF` (`benchmarks/session2/README.md`, "Build notes").
