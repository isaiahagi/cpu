# Tokens outside the pruned file's kept set (check_kept.py)

Kept set: metadata `pruned_head.ids` of `st-prune2-65536.gguf`, 65536 ids; vocabulary 151936 tokens. Tokenizer: official b13024 `llama-tokenize`, original file, no BOS, raw text (no chat template).

In token strings, ␣ marks a leading space (the tokenizer's byte-level space mark).

| prompt type | prompt tokens | outside kept set | official none answer tokens (S1b) | outside kept set | examples outside (answer) |
|---|---|---|---|---|---|
| code | 305 | 4 (1.3%) | 256 | 4 (1.6%) | `_orders`, `discount`, `quantity` |
| refactor | 317 | 5 (1.6%) | 246 | 3 (1.2%) | `(balance`, `_payment` |
| luau | 253 | 26 (10.3%) | 196 | 26 (13.3%) | `(player`, `.Parent`, `.Player`, `:Get`, `Coins`, `FirstChild`, `[player`, `coins` |
| json_edit | 295 | 10 (3.4%) | 231 | 8 (3.5%) | `_fire`, `_players`, `admins`, `bonus`, `difficulty` |
| summary | 226 | 3 (1.3%) | 197 | 2 (1.0%) | `␣Volunteers`, `␣libr` |
| essay | 30 | 0 (0.0%) | 212 | 0 (0.0%) | - |

Single strings from the luau prompt (ids, and whether each is kept):

- "Coins": 1 `"` (kept), 69602 `Coins` (NOT kept), 1 `"` (kept)
- Coins: 69602 `Coins` (NOT kept)
- leaderstats: 37391 `leader` (kept), 16260 `stats` (kept)
- FindFirstChild: 9885 `Find` (kept), 85661 `FirstChild` (NOT kept)
- lastTouch: 4259 `last` (kept), 11309 `Touch` (kept)
