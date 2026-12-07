"""session2 exp_s3: validate checks.py on hand-written answers (no model run). Writes check_tests.txt next to this file.
Each prompt gets: the intended edit (PASS), an echo of the input (FAIL), at least one plausible wrong edit (FAIL), and the
accepted alternative forms (PASS). The validation on real answers is the smoke test (README.md)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import checks

def py(code):
    return '```python\n' + code + '```'

I = checks.INPUTS
CASES = [
    ('rename', 'PASS', py(I['rename'].replace('total', 'total_distance'))),
    ('rename', 'PASS', I['rename'].replace('total', 'total_distance')),  # no fence
    ('rename', 'FAIL', py(I['rename'])),
    ('rename', 'FAIL', py(I['rename'].replace('total = 0.0', 'total_distance = 0.0').replace('total += d', 'total_distance += d'))),  # return line missed
    ('rename', 'FAIL', py(I['rename'].replace('total', 'total_distance').replace('    elapsed = sum(times)\n', '    elapsed = sum(times)  # total time\n    elapsed = float(elapsed)\n'))),
    ('add_param', 'PASS', py(I['add_param'].replace('(amount)', '(amount, currency="$")').replace('return "$" + text', 'return currency + text'))),
    ('add_param', 'PASS', py(I['add_param'].replace('(amount)', "(amount, currency='$')").replace('return "$" + text', 'return f"{currency}{text}"'))),
    ('add_param', 'FAIL', py(I['add_param'])),
    ('add_param', 'FAIL', py(I['add_param'].replace('(amount)', '(amount, currency="$")'))),  # parameter not used
    ('add_param', 'FAIL', py(I['add_param'].replace('(amount)', '(amount, currency)').replace('return "$" + text', 'return currency + text'))),  # no default
    ('change_const', 'PASS', py(I['change_const'].replace('MAX_RETRIES = 3  # try at most 3 times', 'MAX_RETRIES = 5  # try at most 5 times'))),
    ('change_const', 'FAIL', py(I['change_const'])),
    ('change_const', 'FAIL', py(I['change_const'].replace('MAX_RETRIES = 3', 'MAX_RETRIES = 5'))),  # comment kept "3 times"
    ('change_const', 'FAIL', py(I['change_const'].replace('MAX_RETRIES = 3  # try at most 3 times', 'MAX_RETRIES = 5  # try at most 5 times').replace('TIMEOUT_S = 10', 'TIMEOUT_S = 5'))),
    ('off_by_one', 'PASS', py(I['off_by_one'].replace('len(items) - n + 1', 'len(items) - n'))),
    ('off_by_one', 'PASS', py('def last_n(items, n):\n    """Return the last n items of the list, oldest first."""\n    return items[len(items) - n:]\n')),
    ('off_by_one', 'FAIL', py(I['off_by_one'])),
    ('off_by_one', 'FAIL', py(I['off_by_one'].replace('len(items) - n + 1', 'len(items) - n - 1'))),
    ('off_by_one', 'FAIL', py(I['off_by_one'].replace('len(items) - n + 1, len(items)', 'len(items) - n + 1, len(items) + 1'))),
    ('json_values', 'PASS', '```json\n' + I['json_values'].replace('12', '16').replace('300', '240').replace('false', 'true') + '```'),
    ('json_values', 'PASS', '```json\n{"name": "harbor", "round_seconds": 240, "max_players": 16, "weather": "rain", "friendly_fire": true}\n```'),
    ('json_values', 'FAIL', '```json\n' + I['json_values'] + '```'),
    ('json_values', 'FAIL', '```json\n' + I['json_values'].replace('12', '16').replace('300', '240').replace('false', 'true').replace('rain', 'snow') + '```'),
    ('json_values', 'FAIL', '```json\n' + I['json_values'].replace('12', '"16"').replace('300', '240').replace('false', 'true') + '```'),
    ('for_to_while', 'PASS', py('def count_positive(values):\n    count = 0\n    i = 0\n    while i < len(values):\n        if values[i] > 0:\n            count += 1\n        i += 1\n    return count\n')),
    ('for_to_while', 'PASS', py('def count_positive(values):\n    count = 0\n    index = 0\n    while index < len(values):\n        v = values[index]\n        if v > 0:\n            count = count + 1\n        index = index + 1\n    return count\n')),
    ('for_to_while', 'FAIL', py(I['for_to_while'])),
    ('for_to_while', 'FAIL', py('def count_positive(values):\n    count = 0\n    i = 0\n    while i < len(values):\n        if values[i] > 0:\n            count += 1\n            i += 1\n    return count\n')),  # step inside the if
    ('for_to_while', 'FAIL', py('def count_positive(values):\n    count = 0\n    i = 0\n    while i <= len(values):\n        if values[i] > 0:\n            count += 1\n        i += 1\n    return count\n')),  # <=
    ('for_to_while', 'FAIL', py('def count_positive(values):\n    count = 0\n    i = 1\n    while i < len(values):\n        if values[i] > 0:\n            count += 1\n        i += 1\n    return count\n')),  # starts at 1
]

def main():
    out, bad = [], 0
    for name, want, ans in CASES:
        got, why = checks.check(name, ans)
        ok = got == want
        bad += not ok
        out.append('%-4s %-13s expected %-4s got %-4s %s' % ('ok' if ok else 'BAD', name, want, got, why))
    out.append('%d cases, %d disagree with the expected verdict' % (len(CASES), bad))
    text = '\n'.join(out) + '\n'
    open(os.path.join(HERE, 'check_tests.txt'), 'w', encoding='utf-8').write(text)
    print(text)
    return bad

if __name__ == '__main__':
    sys.exit(1 if main() else 0)
