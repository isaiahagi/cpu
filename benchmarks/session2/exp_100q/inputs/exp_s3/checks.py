"""session2 exp_s3: the six edit prompts and one checker per prompt (written before any S3 data; rules in README.md).

A checker decides whether an answer made the requested change and nothing else that the prompt forbids. It never runs the
answer: Python answers are parsed with `ast` and compared as trees (comments are not in the tree; the one prompt about a
comment checks the comment line as text), and the JSON answer is parsed with `json`. The code is taken from the first fenced
block of the answer (an unclosed fence counts to the end of the answer); without a fence the whole answer is used.

check(name, answer) -> (verdict, reason): verdict is 'PASS' or 'FAIL'; reason says why, in a few words.
"""
import ast, copy, json, re

ORDER = ('rename', 'add_param', 'change_const', 'off_by_one', 'json_values', 'for_to_while')

INPUTS = {
    'rename': '''def average_speed(distances, times):
    total = 0.0
    for d in distances:
        total += d
    elapsed = sum(times)
    if elapsed == 0:
        return 0.0
    return total / elapsed
''',
    'add_param': '''def format_price(amount):
    rounded = round(amount, 2)
    text = f"{rounded:.2f}"
    return "$" + text
''',
    'change_const': '''MAX_RETRIES = 3  # try at most 3 times
TIMEOUT_S = 10  # seconds per try


def fetch_with_retry(fetch):
    for attempt in range(MAX_RETRIES):
        result = fetch(timeout=TIMEOUT_S)
        if result is not None:
            return result
    return None
''',
    'off_by_one': '''def last_n(items, n):
    """Return the last n items of the list, oldest first."""
    result = []
    for i in range(len(items) - n + 1, len(items)):
        result.append(items[i])
    return result
''',
    'json_values': '''{
  "name": "harbor",
  "max_players": 12,
  "round_seconds": 300,
  "weather": "rain",
  "friendly_fire": false
}
''',
    'for_to_while': '''def count_positive(values):
    count = 0
    for v in values:
        if v > 0:
            count += 1
    return count
''',
}

TASKS = {
    'rename': ('Rename the variable `total` to `total_distance` everywhere in this Python function. Change nothing else.', 'python', 'function'),
    'add_param': ('Add a parameter `currency` with the default value "$" to this Python function, and use it instead of the hard-coded "$". Change nothing else.', 'python', 'function'),
    'change_const': ('In this Python code, change MAX_RETRIES from 3 to 5 and update its comment to match. Change nothing else.', 'python', 'code'),
    'off_by_one': ('This Python function has an off-by-one error: last_n([1, 2, 3, 4, 5], 2) returns [5] instead of [4, 5]. Fix the error with the smallest change. Change nothing else.', 'python', 'function'),
    'json_values': ('In this JSON, change max_players to 16, round_seconds to 240 and friendly_fire to true. Change nothing else.', 'json', 'JSON'),
    'for_to_while': ('Rewrite this Python function so that it uses a while loop with an index instead of the for loop. Keep its name, its parameter and its behaviour.', 'python', 'function'),
}

def build_prompt(name):
    task, lang, what = TASKS[name]
    lang_name = 'Python' if lang == 'python' else 'JSON'
    return '%s\n\n```%s\n%s```\n\nOutput only the complete %s in one %s code block, with no explanation.' % (task, lang, INPUTS[name], what, lang_name)

FENCE = re.compile(r'```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)```', re.S)
OPEN_FENCE = re.compile(r'```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*)\Z', re.S)

def extract(text):
    m = FENCE.search(text) or OPEN_FENCE.search(text)
    return m.group(1) if m else text

def norm(tree):
    return ast.dump(tree, include_attributes=False)

def parse(code):
    try:
        return ast.parse(code)
    except SyntaxError:
        return None

def single_function(tree, name, params):
    """The tree is exactly one function `name` with these parameter names, or a reason why not."""
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, 'not exactly one function'
    f = tree.body[0]
    if f.name != name:
        return None, 'function renamed to %s' % f.name
    got = [a.arg for a in f.args.args]
    if got != list(params):
        return None, 'parameters %s' % got
    return f, None

class Rename(ast.NodeTransformer):
    def __init__(self, old, new):
        self.old, self.new = old, new
    def visit_Name(self, node):
        if node.id == self.old:
            node.id = self.new
        return node

def check_rename(code):
    t = parse(code)
    if t is None:
        return 'FAIL', 'does not parse'
    names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    if 'total' in names:
        return 'FAIL', '`total` still used'
    if 'total_distance' not in names:
        return 'FAIL', '`total_distance` not used'
    back = Rename('total_distance', 'total').visit(copy.deepcopy(t))
    if norm(back) != norm(ast.parse(INPUTS['rename'])):
        return 'FAIL', 'other changes than the rename'
    return 'PASS', 'renamed, nothing else changed'

def check_add_param(code):
    t = parse(code)
    if t is None:
        return 'FAIL', 'does not parse'
    f, why = single_function(t, 'format_price', ('amount', 'currency'))
    if f is None:
        return 'FAIL', why
    d = f.args.defaults
    if len(d) != 1 or not (isinstance(d[0], ast.Constant) and d[0].value == '$'):
        return 'FAIL', 'default of currency is not "$"'
    src = ast.parse(INPUTS['add_param']).body[0]
    if len(f.body) != 3 or norm(f.body[0]) != norm(src.body[0]) or norm(f.body[1]) != norm(src.body[1]):
        return 'FAIL', 'other lines changed'
    if any(isinstance(n, ast.Constant) and n.value == '$' for n in ast.walk(ast.Module(body=f.body, type_ignores=[]))):
        return 'FAIL', '"$" still hard-coded in the body'
    r = f.body[2]
    if not isinstance(r, ast.Return):
        return 'FAIL', 'last line is not a return'
    v = r.value
    plus = isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add) and isinstance(v.left, ast.Name) and v.left.id == 'currency' and isinstance(v.right, ast.Name) and v.right.id == 'text'
    fstr = (isinstance(v, ast.JoinedStr) and len(v.values) == 2 and all(isinstance(x, ast.FormattedValue) and isinstance(x.value, ast.Name) and x.conversion == -1 and x.format_spec is None for x in v.values)
            and [x.value.id for x in v.values] == ['currency', 'text'])
    if not (plus or fstr):
        return 'FAIL', 'return is not currency + text'
    return 'PASS', 'parameter added and used' + (' (f-string)' if fstr else '')

def check_change_const(code):
    t = parse(code)
    if t is None:
        return 'FAIL', 'does not parse'
    want = ast.parse(INPUTS['change_const'])
    want.body[0].value = ast.Constant(5)
    if norm(t) != norm(want):
        return 'FAIL', 'code other than MAX_RETRIES = 5 changed' if 'MAX_RETRIES' in code else 'MAX_RETRIES missing'
    m = re.search(r'^[ \t]*MAX_RETRIES[ \t]*=[ \t]*5\b[^\n#]*(#[^\n]*)?$', code, re.M)
    if not m or not m.group(1):
        return 'FAIL', 'MAX_RETRIES line has no comment'
    comment = m.group(1)
    if '5' not in comment or '3' in comment:
        return 'FAIL', 'comment not updated: %s' % comment.strip()
    if not re.search(r'^TIMEOUT_S[ \t]*=[ \t]*10[ \t]*#[ \t]*seconds per try[ \t]*$', code, re.M):
        return 'FAIL', 'TIMEOUT_S comment changed'
    return 'PASS', 'value and comment changed'

def check_off_by_one(code):
    t = parse(code)
    if t is None:
        return 'FAIL', 'does not parse'
    fixed = ast.parse(INPUTS['off_by_one'])
    loop = fixed.body[0].body[2]
    loop.iter.args[0] = ast.parse('len(items) - n', mode='eval').body
    if norm(t) == norm(fixed):
        return 'PASS', 'start of range fixed'
    alt = ast.parse(INPUTS['off_by_one'])
    alt.body[0].body[1:] = [ast.parse('return items[len(items) - n:]').body[0]]
    if norm(t) == norm(alt):
        return 'PASS', 'fixed by a slice'
    if norm(t) == norm(ast.parse(INPUTS['off_by_one'])):
        return 'FAIL', 'unchanged'
    return 'FAIL', 'not an accepted fix (read it)'

JSON_WANT = {'name': 'harbor', 'max_players': 16, 'round_seconds': 240, 'weather': 'rain', 'friendly_fire': True}

def check_json_values(code):
    try:
        got = json.loads(code)
    except ValueError:
        return 'FAIL', 'not valid JSON'
    if not isinstance(got, dict):
        return 'FAIL', 'not an object'
    if got == JSON_WANT and all(type(got[k]) is type(v) for k, v in JSON_WANT.items()):
        return 'PASS', 'three values changed, nothing else'
    diff = sorted(set(got) ^ set(JSON_WANT)) + sorted(k for k in set(got) & set(JSON_WANT) if got[k] != JSON_WANT[k] or type(got[k]) is not type(JSON_WANT[k]))
    return 'FAIL', 'differs at %s' % diff

def check_for_to_while(code):
    t = parse(code)
    if t is None:
        return 'FAIL', 'does not parse'
    f, why = single_function(t, 'count_positive', ('values',))
    if f is None:
        return 'FAIL', why
    nodes = list(ast.walk(f))
    if any(isinstance(n, (ast.For, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for n in nodes):
        return 'FAIL', 'still a for loop or comprehension'
    loops = [n for n in nodes if isinstance(n, ast.While)]
    if len(loops) != 1:
        return 'FAIL', '%d while loops' % len(loops)
    w = loops[0]
    if not (w in f.body and isinstance(w.test, ast.Compare) and isinstance(w.test.left, ast.Name) and len(w.test.ops) == 1
            and isinstance(w.test.ops[0], ast.Lt) and norm(w.test.comparators[0]) == norm(ast.parse('len(values)', mode='eval').body)):
        return 'FAIL', 'loop test is not `i < len(values)`'
    i = w.test.left.id
    pre = f.body[:f.body.index(w)]
    inits = {(s.targets[0].id, s.value.value) for s in pre if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and isinstance(s.value, ast.Constant)}
    if (i, 0) not in inits or ('count', 0) not in inits:
        return 'FAIL', 'index or count not set to 0 before the loop'
    step = [s for s in w.body if norm(s) in (norm(ast.parse('%s += 1' % i).body[0]), norm(ast.parse('%s = %s + 1' % (i, i)).body[0]))]
    if len(step) != 1 or any(isinstance(n, (ast.Continue, ast.Break)) for n in ast.walk(w)):
        return 'FAIL', 'index step not exactly once at the top level of the loop body (or continue/break)'
    body = ast.Module(body=[s for s in w.body if s is not step[0]], type_ignores=[])
    sub = 'values[%s]' % i
    reads = [n for n in ast.walk(body) if isinstance(n, ast.Subscript) and norm(n) == norm(ast.parse(sub, mode='eval').body)]
    ifs = [n for n in ast.walk(body) if isinstance(n, ast.If)]
    if not reads or len(ifs) != 1:
        return 'FAIL', 'loop body does not read values[%s] or has %d ifs' % (i, len(ifs))
    test = ifs[0].test
    alias = {s.targets[0].id for s in body.body if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and norm(s.value) == norm(ast.parse(sub, mode='eval').body)}
    ok_test = (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Gt) and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == 0
               and (norm(test.left) == norm(ast.parse(sub, mode='eval').body) or (isinstance(test.left, ast.Name) and test.left.id in alias)))
    inc = [s for s in ifs[0].body if norm(s) in (norm(ast.parse('count += 1').body[0]), norm(ast.parse('count = count + 1').body[0]))]
    if not ok_test or len(ifs[0].body) != 1 or not inc or ifs[0].orelse:
        return 'FAIL', 'the if is not `values[i] > 0: count += 1`'
    if not (isinstance(f.body[-1], ast.Return) and isinstance(f.body[-1].value, ast.Name) and f.body[-1].value.id == 'count'):
        return 'FAIL', 'does not return count'
    return 'PASS', 'while loop with index %s' % i

CHECKS = {'rename': check_rename, 'add_param': check_add_param, 'change_const': check_change_const,
          'off_by_one': check_off_by_one, 'json_values': check_json_values, 'for_to_while': check_for_to_while}

def check(name, answer):
    if name not in CHECKS:
        return 'n/a', ''
    return CHECKS[name](extract(answer))
