"""Fetch the three eval datasets (Hugging Face datasets-server JSON rows API) and the
Google IFEval checker sources (github.com/google-research). Stdlib only.

Writes data/{gsm8k_test,humaneval,ifeval}.jsonl and ifeval/*.py. Records SHA256 of every file.
"""
import hashlib, json, os, sys, time, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
IFE = os.path.join(HERE, "instruction_following_eval")
os.makedirs(DATA, exist_ok=True)
os.makedirs(IFE, exist_ok=True)


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "crack-the-cpu-eval"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def rows(dataset: str, config: str, split: str, total: int):
    out = []
    for off in range(0, total, 100):
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": off, "length": min(100, total - off)})
        j = json.loads(get("https://datasets-server.huggingface.co/rows?" + q))
        out.extend(r["row"] for r in j["rows"])
    return out


def write_jsonl(name: str, items):
    p = os.path.join(DATA, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return p


def sha(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


manifest = {}
g = rows("openai/gsm8k", "main", "test", 1319)
assert len(g) == 1319, len(g)
manifest["gsm8k_test.jsonl"] = sha(write_jsonl("gsm8k_test.jsonl", g))

h = rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
assert len(h) == 164, len(h)
manifest["humaneval.jsonl"] = sha(write_jsonl("humaneval.jsonl", h))

i = rows("google/IFEval", "default", "train", 541)
assert len(i) == 541, len(i)
manifest["ifeval.jsonl"] = sha(write_jsonl("ifeval.jsonl", i))

base = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/"
for fn in ("instructions.py", "instructions_registry.py", "instructions_util.py", "evaluation_lib.py"):
    p = os.path.join(IFE, fn)
    open(p, "wb").write(get(base + fn))
    manifest["instruction_following_eval/" + fn] = sha(p)

json.dump(manifest, open(os.path.join(HERE, "data_manifest.json"), "w"), indent=2)
print(json.dumps(manifest, indent=2))

