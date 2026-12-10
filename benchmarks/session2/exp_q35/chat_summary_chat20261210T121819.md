run chat20261210T121819: 60 replies; machine load before each reply: median 37.0%, max 85%, replies above 30%: 40

| config | replies | mean tok/s | round means | min | max | replies >= 60 | draft accepted | rule G (>= 60) |
|---|---|---|---|---|---|---|---|---|
| 4b_p122_mtp3 | 12 | 18.2 | 16.8, 19.0, 18.9 | 12.1 | 21.4 | 0/12 | 1815/2469 (74%) | no |
| 4b_stock | 12 | 9.8 | 9.4, 10.0, 9.9 | 8.7 | 10.1 | 0/12 | - | no |
| 4b_stock_mtp3 | 12 | 15.7 | 15.4, 16.1, 15.7 | 13.0 | 18.5 | 0/12 | 1788/2445 (73%) | no |
| 4b_off_mtp3 | 12 | 15.4 | 15.6, 15.0, 15.6 | 12.2 | 17.7 | 0/12 | 1815/2469 (74%) | no |
| 4b_p122 | 12 | 10.9 | 10.6, 11.1, 11.0 | 9.7 | 11.7 | 0/12 | - | no |

Speed ratios (same prompt, same round):
  4b_stock_mtp3 / 4b_stock: x1.613 (range x1.320 to x2.056, n=12)

Same reply text (rule L and head checks), per (round, prompt):
  4b_stock_mtp3 vs 4b_stock: 3/12 identical
     prompt 0: first difference at char 194: [4b_stock] ...omplexity** ($O(1)$) for searching, inserting, and...  [4b_stock_mtp3] ...omplexity** ($O(1)$) for insertion, deletion, and ...
     prompt 2: first difference at char 387: [4b_stock] ....80$$\n\n**Cost of pencils: $\$4.80$**\n\n### Step 2: ...  [4b_stock_mtp3] ....80$$\n\n**Cost of pencils:** $\$4.80$\n\n### Step 2: ...
     prompt 3: first difference at char 199: [4b_stock] ... afternoon instead? I've got a few things lined up...  [4b_stock_mtp3] ... afternoon instead? I've been having a bit of trou...

Same config, rounds identical?
  4b_p122_mtp3: prompts with one text across rounds: 4/4
  4b_stock: prompts with one text across rounds: 4/4
  4b_stock_mtp3: prompts with one text across rounds: 4/4
  4b_off_mtp3: prompts with one text across rounds: 4/4
  4b_p122: prompts with one text across rounds: 4/4
