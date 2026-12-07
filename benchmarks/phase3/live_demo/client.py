"""Live demo window: asks a local llama-server one question and shows the answer as it is written, with the speed in the window title.

The server runs on this PC's CPU only. The window title and a small state file are updated about twice a second, so a screenshot taken
while the answer is being written shows the real speed at that moment. The complete answer and a token-count log are saved next to the images.

usage: client.py PORT STATE_FILE OUT_PREFIX [max_tokens]
"""
import ctypes, json, os, sys, time, urllib.request

PORT, STATE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 320
PROMPT = ("In plain words, why can a normal PC with no graphics card run a 35-billion-parameter AI model? "
          "Then write a short Python function that tells whether a number is prime.")
TITLE = "Qwen4-35B-A3B on CPU"


def _hook(t, v, tb):
    # an uncaught error is written to a file and shown, and the window stays open for two minutes so that it can be read
    import traceback
    with open(OUT + ".error.txt", "w", encoding="utf-8") as f:
        traceback.print_exception(t, v, tb, file=f)
    print("\n [error] " + repr(v), flush=True)
    time.sleep(120)


sys.excepthook = _hook


def title(s):
    ctypes.windll.kernel32.SetConsoleTitleW(f"{TITLE} | {s}")


def write_state(d):
    # Windows refuses to replace a file that another program has open at that moment (the stats window and the capture script read it),
    # so try a few times and, if that fails, write the file directly. A missed update is harmless: the next one comes 0.4 s later.
    tmp = STATE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        for _ in range(8):
            try:
                os.replace(tmp, STATE)
                return
            except PermissionError:
                time.sleep(0.05)
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(d, f)
    except OSError:
        pass


os.system("chcp 65001 >nul")   # the console may not be able to show every character the model writes (the first demo run crashed on one)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.system("mode con cols=104 lines=36")
title("connecting")
print(" Qwen4-35B-A3B (UD-IQ1_S, 19.8 GiB) on this PC's CPU. Setup (our text): CPU build, -ngl 0.")
print(" " + "-" * 100)
print(" You: " + PROMPT)
print()
print(" Qwen4: ", end="", flush=True)
body = {"messages": [{"role": "user", "content": PROMPT}], "stream": True, "max_tokens": MAXTOK, "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.time()
n, first, last = 0, None, 0.0
text, log = [], []
write_state({"tokens": 0, "elapsed": 0.0, "tok_s": 0.0, "done": False})
title("reading the prompt")
with urllib.request.urlopen(req, timeout=1800) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        j = json.loads(data)
        ch = (j.get("choices") or [{}])[0].get("delta", {})
        piece = ch.get("content") or ch.get("reasoning_content")
        if not piece:
            continue
        now = time.time()
        if first is None:
            first = now
        n += 1
        text.append(piece)
        print(piece, end="", flush=True)
        if now - last > 0.4:
            last = now
            rate = (n - 1) / (now - first) if now > first else 0.0
            title(f"{n} tokens | {rate:.1f} tokens/s | {now - t0:.0f} s")
            write_state({"tokens": n, "elapsed": now - t0, "tok_s": rate, "done": False})
            log.append(f"{now - t0:.2f},{n},{rate:.2f}")
end = time.time()
rate = (n - 1) / (end - first) if first and end > first else 0.0
title(f"done: {n} tokens | {rate:.1f} tokens/s | {end - t0:.0f} s")
write_state({"tokens": n, "elapsed": end - t0, "tok_s": rate, "done": True})
print()
print()
print(f" [done] {n} tokens in {end - first:.1f} s after the first token = {rate:.2f} tokens per second (first token after {first - t0:.1f} s)")
with open(OUT + ".answer.txt", "w", encoding="utf-8") as f:
    f.write("PROMPT: " + PROMPT + "\n\nANSWER:\n" + "".join(text) + "\n")
with open(OUT + ".tokens.csv", "w", encoding="utf-8") as f:
    f.write("seconds_since_request,tokens_so_far,tokens_per_second_since_first_token\n" + "\n".join(log) + "\n")
# keep the window open until the capture script closes it
time.sleep(600)
