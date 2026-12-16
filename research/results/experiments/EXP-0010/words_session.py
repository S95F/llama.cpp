"""EXP-0010, arm `words`: the long prompt of Codey's speed check against source code of the same length.

    python research/results/experiments/EXP-0010/words_session.py --out C:/nsys/exp0010/words.jsonl

Codey's scripts/llama_speed_check.py (2026-12-15) reads 15,000 words drawn from a list of 20. prompt() below is its
function, so `words` requests are its long prompt, seeds 10 and 11. The `code` requests are source text of commit
d854d98ba, cut to about as many tokens. All are raw /completion requests with the prompt cache off, as the check sends.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COMMIT = "d854d98ba"
WORDS = ("module function return value buffer thread config parser token request "
         "worker cache expert layer kernel stream socket handle error result index").split()
# 48,000 chars of arg.cpp were 12,336 tokens in this experiment's warm-up
CODE_CHARS = 58500


def prompt(n_words, seed):
    rng = random.Random(seed)
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return ("Below is a list of words from a code review. Summarise in plain prose "
            "what kind of program it might describe.\n\n" + body + "\n\nSummary:")


def git_show(path):
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{path}"], check=True, capture_output=True).stdout.decode("utf-8", "replace").replace("\r\n", "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    arg_cpp = git_show("common/arg.cpp")
    context_cpp = git_show("src/llama-context.cpp")
    texts = [
        ("warmup", arg_cpp[:48000]),
        ("words", prompt(15000, 10)),
        ("words", prompt(15000, 11)),
        ("code", arg_cpp[48000:48000 + CODE_CHARS]),
        ("code", context_cpp[:CODE_CHARS]),
        ("words", prompt(15000, 10)),
        ("code", arg_cpp[48000:48000 + CODE_CHARS]),
    ]
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        for label, text in texts:
            out.write(json.dumps({"_label": label, "_conv": label, "_endpoint": "/completion", "prompt": text, "n_predict": 64,
                                  "cache_prompt": False, "ignore_eos": True, "stream": True}) + "\n")
    print(f"{len(texts)} requests: " + ", ".join(f"{label} {len(text)} chars" for label, text in texts))


if __name__ == "__main__":
    main()
