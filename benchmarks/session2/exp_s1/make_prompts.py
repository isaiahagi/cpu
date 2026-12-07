"""Write exp_s1/prompts.json: the S0 warm-up, essay and code-rewrite prompts copied unchanged from exp_b0/prompts.json, plus four new
prompt types written for S1. usage: python -I make_prompts.py SESSION2_DIR"""
import io, json, os, sys

S2 = os.path.abspath(sys.argv[1])
b0 = json.load(io.open(os.path.join(S2, 'exp_b0', 'prompts.json'), encoding='utf-8'))

REFACTOR = '''Refactor the following Python function by renaming identifiers only: rename the function `calc` to `monthly_payment`, the parameter `p` to `principal`, `r` to `annual_rate`, `n` to `years`, the local variable `m` to `monthly_rate` and `k` to `n_payments`. Keep everything else exactly the same. Output only the complete code, with no explanation.

```python
def calc(p, r, n, extra=0.0):
    """Payment per month for a loan of p at yearly rate r over n years."""
    if p <= 0 or n <= 0:
        raise ValueError("p and n must be positive")
    k = n * 12
    if r == 0:
        return round(p / k + extra, 2)
    m = r / 12.0
    factor = (1 + m) ** k
    base = p * m * factor / (factor - 1)
    return round(base + extra, 2)


def schedule(p, r, n):
    rows = []
    balance = p
    m = r / 12.0
    pay = calc(p, r, n)
    for month in range(1, n * 12 + 1):
        interest = balance * m
        balance = balance + interest - pay
        rows.append((month, round(interest, 2), round(max(balance, 0.0), 2)))
    return rows
```'''

LUAU = '''Here is a Roblox Luau server script. Add one feature: each player may collect from the pad at most 5 times; after that, touching the pad does nothing for that player. Keep the rest of the script unchanged and output the complete script only, with no explanation.

```lua
local Players = game:GetService("Players")

local pad = script.Parent
local REWARD = 10
local COOLDOWN = 2

local lastTouch = {}

local function getCoins(player)
	local stats = player:FindFirstChild("leaderstats")
	if not stats then
		return nil
	end
	return stats:FindFirstChild("Coins")
end

local function onTouched(hit)
	local character = hit.Parent
	local player = Players:GetPlayerFromCharacter(character)
	if not player then
		return
	end
	local now = os.clock()
	if lastTouch[player] and now - lastTouch[player] < COOLDOWN then
		return
	end
	lastTouch[player] = now
	local coins = getCoins(player)
	if coins then
		coins.Value += REWARD
	end
end

Players.PlayerRemoving:Connect(function(player)
	lastTouch[player] = nil
end)

pad.Touched:Connect(onTouched)
```'''

JSON_EDIT = '''Edit the following JSON document: set "max_players" to 24, set "round_length_seconds" to 300, and change the "difficulty" of the map "harbor" to "hard". Change nothing else. Output only the complete JSON document, with no explanation.

```json
{
  "server_name": "Evening League",
  "region": "eu-west",
  "max_players": 16,
  "round_length_seconds": 240,
  "friendly_fire": false,
  "voice_chat": true,
  "maps": [
    {"name": "harbor", "difficulty": "normal", "weather": "rain", "enabled": true},
    {"name": "quarry", "difficulty": "easy", "weather": "clear", "enabled": true},
    {"name": "old_mill", "difficulty": "normal", "weather": "fog", "enabled": false},
    {"name": "summit", "difficulty": "hard", "weather": "snow", "enabled": true}
  ],
  "scoring": {"win": 3, "draw": 1, "loss": 0, "bonus_per_capture": 2},
  "admins": ["mod_amber", "mod_basil", "mod_cedar"],
  "motd": "Welcome to the evening league. Play fair and have fun."
}
```'''

SUMMARY = '''Summarize the following text in about 120 words. Quote at least three of its sentences word for word, in quotation marks.

The town library opened its new reading room in March, after two years of building work. The room faces the river and has tall windows on three sides. Most visitors come in the morning, when the light is best and the room is quiet. The librarians moved the local history collection there first, because it had been stored in boxes since the old building closed. Volunteers spent six weeks sorting maps, letters and photographs into labelled drawers. Some of the photographs show the same street at fifty-year intervals, and visitors often stand in front of them for a long time. The room also has twelve study desks with power outlets, which students booked within days of the opening. In the afternoons, a reading group for older residents meets at the long table by the east window. The library plans to add a small exhibition space in the autumn, if the town council approves the budget. For now, the staff say the busiest question at the front desk is simply where the new room is.'''

out = {'warmup': b0['warmup'], 'code': b0['code'], 'refactor': REFACTOR, 'luau': LUAU, 'json_edit': JSON_EDIT, 'summary': SUMMARY, 'essay': b0['essay']}
assert out['code'] == b0['code'] and out['essay'] == b0['essay']
io.open(os.path.join(S2, 'exp_s1', 'prompts.json'), 'w', encoding='utf-8', newline='\n').write(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
print({k: len(v) for k, v in out.items()})
