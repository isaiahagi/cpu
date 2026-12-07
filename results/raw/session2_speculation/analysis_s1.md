# exp_s1 post-hoc description (analyze_s1.py)

## A. Which texts are the same (first 12 hex digits of the text SHA256)

| prompt | S1a none | S1b none | S1b p_off_none (v2 server, pruned file, head off) | S1b p_on_none (head on) | official none = p_off_none | p_off_none = p_on_none |
|---|---|---|---|---|---|---|
| code | be51f2bf92b1 | be51f2bf92b1 | eae7aa32e544 | 6c48057c22a1 | NO | NO |
| refactor | 15e7006747be | 15e7006747be | 15e7006747be | 376f7316deac | yes | NO |
| luau | d3d7afd0bf8f | d3d7afd0bf8f | d3d7afd0bf8f | ac59e61e9373 | yes | NO |
| json_edit | 8da8081d478f | 8da8081d478f | 8da8081d478f | cadecce42179 | yes | NO |
| summary | e99871a87c9e | e99871a87c9e | e99871a87c9e | 2ffc0542ad95 | yes | NO |
| essay | 1172073f4008 | 1172073f4008 | 42e22eabaa0f | 42e22eabaa0f | NO | yes |

## B. Geometric mean of the speed ratio over none across the six prompt types (S1b, official server)

| setting | geometric mean ratio | prompt types with changed text |
|---|---|---|
| sim_k12_d16 | 1.508 | summary |
| sim_k12_d48 | 1.609 | summary |
| mod_k16_d32_min4 | 1.530 | none |
| sim_k8_d48 | 1.498 | summary |
| mod_k24_d64_min48 | 1.567 | none |

## C. Sensitivity: the S1b decisions without launches whose load before start was above 30 percent or not read

Launches left out: [0, 3] (seq numbers of run s1b20261207T060105).

| prompt | setting | all launches | without them | same decision |
|---|---|---|---|---|
| code | sim_k12_d16 | +98.9% LEVER | +99.2% LEVER (n 4/3) | yes |
| code | sim_k12_d48 | +144.9% LEVER | +144.9% LEVER (n 4/4) | yes |
| code | mod_k16_d32_min4 | +124.2% LEVER | +123.8% LEVER (n 4/3) | yes |
| code | sim_k8_d48 | +145.0% LEVER | +145.0% LEVER (n 4/4) | yes |
| code | mod_k24_d64_min48 | +135.2% LEVER | +135.2% LEVER (n 4/4) | yes |
| refactor | sim_k12_d16 | +4.9% neutral | +4.9% neutral (n 4/3) | yes |
| refactor | sim_k12_d48 | -5.8% HARMFUL | -5.8% HARMFUL (n 4/4) | yes |
| refactor | mod_k16_d32_min4 | +0.0% neutral | +0.7% neutral (n 4/3) | yes |
| refactor | sim_k8_d48 | -38.4% HARMFUL | -38.4% HARMFUL (n 4/4) | yes |
| refactor | mod_k24_d64_min48 | +7.1% neutral | +7.1% neutral (n 4/4) | yes |
| luau | sim_k12_d16 | +99.1% LEVER | +98.6% LEVER (n 4/3) | yes |
| luau | sim_k12_d48 | +129.8% LEVER | +129.8% LEVER (n 4/4) | yes |
| luau | mod_k16_d32_min4 | +105.0% LEVER | +104.7% LEVER (n 4/3) | yes |
| luau | sim_k8_d48 | +140.8% LEVER | +140.8% LEVER (n 4/4) | yes |
| luau | mod_k24_d64_min48 | +106.0% LEVER | +106.0% LEVER (n 4/4) | yes |
| json_edit | sim_k12_d16 | +47.3% LEVER | +46.6% LEVER (n 4/3) | yes |
| json_edit | sim_k12_d48 | +47.0% LEVER | +47.0% LEVER (n 4/4) | yes |
| json_edit | mod_k16_d32_min4 | +30.5% LEVER | +30.4% LEVER (n 4/3) | yes |
| json_edit | sim_k8_d48 | +31.9% LEVER | +31.9% LEVER (n 4/4) | yes |
| json_edit | mod_k24_d64_min48 | +30.4% LEVER | +30.4% LEVER (n 4/4) | yes |
| summary | sim_k12_d16 | +98.4% text changed | +98.4% text changed (n 4/3) | yes |
| summary | sim_k12_d48 | +125.3% text changed | +125.3% text changed (n 4/4) | yes |
| summary | mod_k16_d32_min4 | +113.8% LEVER | +112.5% LEVER (n 4/3) | yes |
| summary | sim_k8_d48 | +135.4% text changed | +135.4% text changed (n 4/4) | yes |
| summary | mod_k24_d64_min48 | +115.6% LEVER | +115.6% LEVER (n 4/4) | yes |
| essay | sim_k12_d16 | -3.1% neutral | +0.2% neutral (n 4/3) | yes |
| essay | sim_k12_d48 | -1.1% neutral | -1.1% neutral (n 4/4) | yes |
| essay | mod_k16_d32_min4 | +0.1% neutral | -0.8% neutral (n 4/3) | yes |
| essay | sim_k8_d48 | -0.0% neutral | -0.0% neutral (n 4/4) | yes |
| essay | mod_k24_d64_min48 | +1.5% neutral | +1.5% neutral (n 4/4) | yes |

## D. Draft acceptance (accepted / drafted, all requests of the cell)

| prompt | sim_k12_d16 | sim_k12_d48 | mod_k16_d32_min4 | sim_k8_d48 | mod_k24_d64_min48 | p_off_best | p_on_best |
|---|---|---|---|---|---|---|---|
| code | 916/916 (100%) | 956/956 (100%) | 928/928 (100%) | 968/968 (100%) | 912/912 (100%) | 405/807 (50%) | 531/609 (87%) |
| refactor | 216/384 (56%) | 224/768 (29%) | 168/440 (38%) | 308/2496 (12%) | 120/156 (77%) | 90/117 (77%) | 0/0 |
| luau | 696/704 (99%) | 724/768 (94%) | 700/768 (91%) | 740/768 (96%) | 680/768 (89%) | 510/576 (89%) | 0/192 (0%) |
| json_edit | 684/896 (76%) | 716/1152 (62%) | 640/1140 (56%) | 776/1536 (51%) | 556/1024 (54%) | 417/768 (54%) | 87/666 (13%) |
| summary | 700/704 (99%) | 728/768 (95%) | 704/768 (92%) | 744/768 (97%) | 684/768 (89%) | 513/576 (89%) | 228/384 (59%) |
| essay | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

## E. Absolute speeds: pruned head plus speculation against speculation alone on the official program (S1b)

Different programs (v2 server: MSVC build of b13024 plus the session2 head patch; official: the b13024 release), so the texts differ too (table A). Descriptive only.

| prompt | official none | official mod_k24_d64_min48 | v2 p_on_none | v2 p_on_best (head on, mod_k24_d64_min48) | p_on_best vs official mod_k24 (percent, 95% interval) |
|---|---|---|---|---|---|
| code | 56.54 | 133.02 | 65.61 | 103.53 | -22.2 (-24.6 to -19.7) |
| refactor | 56.10 | 60.06 | 66.36 | 64.44 | +7.3 (+2.5 to +12.1) |
| luau | 57.17 | 117.75 | 65.80 | 59.57 | -49.4 (-54.7 to -44.1) |
| json_edit | 56.27 | 73.37 | 65.11 | 51.55 | -29.7 (-30.9 to -28.6) |
| summary | 56.69 | 122.24 | 66.43 | 75.89 | -37.9 (-40.9 to -34.9) |
| essay | 59.70 | 60.60 | 70.83 | 71.26 | +17.6 (+13.1 to +22.0) |

## F. Where the changed texts first differ (60 characters of each text from 30 before the first difference)

- s1b20261207T060105, sim_k12_d48 against none, summary: first difference at character 985.
  - none: ` simply where the new room is.`
  - sim_k12_d48: ` simply where the new room is. (120 words)`
- s1a20261207T054921, sim_k4_d8 against none, essay: first difference at character 1088.
  - none: `By investing in trees, cities address climate challenges, en`
  - sim_k4_d8: `By investing in trees, cities enhance their quality of life,`
- s1a20261207T054921, mapk_k12_d48 against none, summary: first difference at character 985.
  - none: ` simply where the new room is.`
  - mapk_k12_d48: ` simply where the new room is. (120 words)`
- s1b20261207T060105, p_on_best against p_on_none, luau: first difference at character 317.
  - p_on_none: ` return stats:FindFirstChild("Coin")\nend\n\nlocal function onT`
  - p_on_best: ` return stats:FindFirstChild("playerstats")\nend\n\nlocal funct`
- s1b20261207T060105, p_off_best against p_off_none, summary: first difference at character 985.
  - p_off_none: ` simply where the new room is.`
  - p_off_best: ` simply where the new room is. (120 words)`

## G. Load before each launch

- s1a20261207T054921: 18 launches; not read: none; above 30 percent: [(0, 'mapk_k4_d16', 45.0), (7, 'sim_k4_d48', 47.0), (15, 'none', 34.0)].
- s1b20261207T060105: 36 launches; not read: [3]; above 30 percent: [(0, 'sim_k12_d16', 57.0)].
