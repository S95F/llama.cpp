"""Write a synthetic coding-agent session as request bodies for agent_replay.py, one JSON object per line.

    python moe-bench/agent_session.py --out C:/nsys/exp0010/session.jsonl
    python moe-bench/agent_session.py --session 2 --seed 2 --out session2.jsonl    (another task on other files)

The shape follows Codey's live runs on llama-server (research/BENCHMARKS.md B8): a fixed prompt of system text and tools,
one conversation that grows by a tool call and its result per request, results that are mostly small with a few file
pages, a history cut that moves in half-budget steps, a sub-agent and a chat-topic request on the same slot, and a system
prompt whose end changes between user turns.

All text comes from files of one fixed commit, so the same arguments give the same bytes on any later tree.
Keys that start with "_" are labels for the replay, not part of the request.
"""
import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORPUS_COMMIT = "d854d98ba"
# the parts of a session that belong to its task. Session 1 is B8. Session 2 keeps the fixed prompt and the shape,
# for a profile or a setting that must hold on a task B8 did not see
SESSIONS = {
    1: {"files": ["src/llama-context.cpp", "src/llama-kv-cache.cpp", "common/sampling.cpp", "src/llama-model-loader.cpp"],
        "symbol": "llama_memory_seq_rm", "used": "llama_decode", "dir": "src", "build": "cmake --build build --target llama",
        "task": "The build of llama-server fails after the last merge. Find the cause, fix it, and make sure the "
                "tests of the memory module still pass. Tell me what you changed and why.",
        "sub": "List every caller of llama_memory_seq_rm and say which of them check its result.",
        "sub_result": "The helper found 14 callers in 6 files. Nine check the result and five do not:\n",
        "turns": [("The build failed because a call kept the old signature. I updated it and the tests of the memory module pass.",
                   "Good. Now check whether any other file still calls the old signature."),
                  ("No other file calls the old signature.",
                   "Then add a short comment above the call that says why its result is checked.")]},
    2: {"files": ["tools/server/server-context.cpp", "common/chat.cpp", "src/llama-vocab.cpp", "src/llama-grammar.cpp"],
        "symbol": "common_chat_parse", "used": "common_tokenize", "dir": "tools/server", "build": "cmake --build build --target llama-server",
        "task": "A request with a JSON schema sometimes gets an empty reply from llama-server. Find where the grammar is "
                "set up for a slot, fix the cause, and add a test for it. Tell me what you changed and why.",
        "sub": "List every place that builds a grammar from a JSON schema and say which of them handle an empty schema.",
        "sub_result": "The helper found 9 places in 4 files. Six handle an empty schema and three do not:\n",
        "turns": [("The reply was empty because the grammar was reset after the first token. I moved the reset and added a test, which passes.",
                   "Good. Now check whether the same reset happens when a request has tools."),
                  ("It does not: the tools path builds its grammar once for each request.",
                   "Then write down in the README of the server when a grammar is built again.")]},
}
PROSE_FILES = ["docs/build.md", "docs/development/HOWTO-add-model.md"]
WARMUP_FILE = "common/arg.cpp"

# Codey estimates tokens as chars / 4 and fits the history to min(n_ctx / 2, 32768) of them
HISTORY_BUDGET = 24576
SYSTEM_CHARS = 16000
PAGE_CHARS = 24000
WARMUP_CHARS = 48000
MAX_TOKENS = 6144

TOOLS = [
    ("read_file", "Read a file, or a range of its lines. Long files come in pages; ask for the next page by start_line.",
        {"path": "string", "start_line": "integer", "max_lines": "integer"}, ["path"]),
    ("write_file", "Create a file or replace its whole content. Prefer edit_file for a change to an existing file.",
        {"path": "string", "content": "string"}, ["path", "content"]),
    ("edit_file", "Replace one exact occurrence of old_string in a file with new_string. The match must be unique.",
        {"path": "string", "old_string": "string", "new_string": "string"}, ["path", "old_string", "new_string"]),
    ("replace_in_files", "Replace a literal string in every file that a glob matches, and report the count per file.",
        {"glob": "string", "find": "string", "replace": "string"}, ["glob", "find", "replace"]),
    ("move_code", "Move a top-level item, with its comments and attributes, from one file to another.",
        {"from": "string", "symbol": "string", "to": "string", "at_line": "integer"}, ["from", "symbol", "to"]),
    ("search", "Search the project for a regular expression. Returns matching lines with their file and line number.",
        {"query": "string", "glob": "string", "max_results": "integer"}, ["query"]),
    ("references", "List the places where a symbol is used, grouped by file.",
        {"symbol": "string"}, ["symbol"]),
    ("outline", "List the top-level symbols of a file with their line ranges, without the bodies.",
        {"path": "string"}, ["path"]),
    ("list_files", "List the files under a directory, optionally filtered by a glob.",
        {"path": "string", "glob": "string"}, ["path"]),
    ("run_command", "Run a shell command in the project root and return its exit code and output.",
        {"command": "string", "timeout_secs": "integer"}, ["command"]),
    ("update_plan", "Record or update the list of steps for the current task, with the status of each.",
        {"steps": "string"}, ["steps"]),
    ("spawn_agents", "Give a self-contained sub-task to a helper agent and wait for its summary.",
        {"task": "string"}, ["task"]),
    ("note", "Save a short note that stays visible after older messages are removed from the context.",
        {"text": "string"}, ["text"]),
    ("find_context", "Find the code most related to a question, ranked, with a few lines around each hit.",
        {"question": "string", "max_results": "integer"}, ["question"]),
    ("undo_edit", "Take back the last change this session made to a file.",
        {"path": "string"}, ["path"]),
    ("web_fetch", "Fetch a web page and return its readable text.",
        {"url": "string"}, ["url"]),
]

SAY = [
    "I will look at how this is used before changing it.",
    "Next I check the callers, so that the change does not break them.",
    "That matches what I expected. I continue with the next part of the file.",
    "The function is longer than one page, so I read the rest of it.",
    "I run the build to see whether the last edit compiles.",
    "Let me find where this value is set.",
]


def git_show(path):
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{CORPUS_COMMIT}:{path}"], check=True, capture_output=True).stdout.decode("utf-8", "replace").replace("\r\n", "\n")


class Text:
    # hands out consecutive slices of a text, each ending at a line break
    def __init__(self, text, start=0):
        self.text = text
        self.pos = start % len(text)

    def take(self, n):
        if self.pos + n > len(self.text):
            self.pos = 0
        end = self.text.rfind("\n", self.pos, self.pos + n)
        end = end if end > self.pos else self.pos + n
        out = self.text[self.pos:end]
        self.pos = end + 1
        return out


def tools_json():
    return [{"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": req}}} for name, desc, props, req in TOOLS]


def system_text(prose, edit_calls):
    head = ("You are Codey, a coding agent that works in the user's repository through the tools below. "
            "Read before you edit, keep each change small, and run the build after a change. "
            "Answer in plain text when the task is done.\n\n# Project guidance\n\n")
    history = ("\n\n# Tool history for `edit` tasks\n\n"
               f"- `edit_file` - 97% over {edit_calls} calls\n"
               f"- `write_file` - 94% over {edit_calls // 4} calls\n"
               f"- `replace_in_files` - 92% over {edit_calls // 11} calls\n")
    return head + prose[:SYSTEM_CHARS - len(head) - len(history)] + history


def est_tokens(msg):
    chars = len(msg.get("content") or "")
    for call in msg.get("tool_calls", []):
        chars += len(call["function"]["name"]) + len(call["function"]["arguments"])
    return chars // 4 + 4


class Conversation:
    def __init__(self, name, task, code, rng, session):
        self.name = name
        self.s = session
        self.msgs = [{"role": "user", "content": task}]
        self.cut = 0
        self.code = code
        self.rng = rng
        self.n_call = 0

    def call(self, tool, args):
        self.n_call += 1
        self.msgs.append({"role": "assistant", "content": self.rng.choice(SAY), "tool_calls": [
            {"id": f"{self.name}_{self.n_call}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]})

    def result(self, text):
        self.msgs.append({"role": "tool", "tool_call_id": f"{self.name}_{self.n_call}", "content": text})

    def small(self):
        tool = self.rng.choices(["search", "run_command", "edit_file", "references", "outline", "list_files"], [4, 3, 3, 2, 1, 1])[0]
        path = self.rng.choice(self.s["files"])
        if tool == "edit_file":
            old = self.code.take(self.rng.randint(200, 900))
            self.call(tool, {"path": path, "old_string": old, "new_string": self.code.take(self.rng.randint(200, 900))})
            self.result(f"Edited {path}: 1 replacement.")
            return
        args = {"search": {"query": self.s["symbol"]}, "run_command": {"command": self.s["build"]},
                "references": {"symbol": self.s["used"]}, "outline": {"path": path}, "list_files": {"path": self.s["dir"]}}[tool]
        self.call(tool, args)
        self.result(self.code.take(int(min(3800, max(60, self.rng.lognormvariate(math.log(900), 0.9))))))

    def page(self):
        path = self.rng.choice(self.s["files"])
        self.call("read_file", {"path": path, "start_line": self.rng.randint(1, 4000), "max_lines": 600})
        self.result(f"{path}\n" + self.code.take(PAGE_CHARS))

    def fitted(self):
        # message 0, a marker and a suffix; the cut moves only when the kept part no longer fits, and then to half the budget
        msgs = self.msgs
        kept = msgs[self.cut:] if self.cut else msgs[1:]
        moved = False
        if est_tokens(msgs[0]) + sum(est_tokens(m) for m in kept) > HISTORY_BUDGET:
            cut = max(self.cut, 1)
            while cut < len(msgs) - 2 and (msgs[cut]["role"] != "assistant" or sum(est_tokens(m) for m in msgs[cut:]) > HISTORY_BUDGET // 2):
                cut += 1
            moved = cut != self.cut
            self.cut = cut
        if not self.cut:
            return list(msgs), moved
        first = dict(msgs[0])
        first["content"] += f"\n\n[{self.cut - 1} earlier messages were removed to fit the context window. Read again only the lines you need.]"
        return [first] + msgs[self.cut:], moved


def build(seed, session):
    rng = random.Random(seed)
    s = SESSIONS[session]
    code = "\n".join(git_show(p) for p in s["files"])
    prose = "\n".join(git_show(p) for p in PROSE_FILES)
    tools = tools_json()
    system = system_text(prose, 132)
    out = []

    def emit(conv, label):
        msgs, moved = conv.fitted()
        out.append({"_label": "cut_move" if moved else label, "_conv": conv.name, "model": "local",
                    "messages": [{"role": "system", "content": system}] + msgs, "stream": True,
                    "stream_options": {"include_usage": True}, "tools": tools, "max_tokens": MAX_TOKENS})

    def rounds(conv, n, kind, label):
        for _ in range(n):
            conv.page() if kind == "page" else conv.small()
            emit(conv, label)

    # pages of other text come into memory before the session, as in Codey's speed check
    out.append({"_label": "warmup", "_conv": "warmup", "_endpoint": "/completion", "prompt": git_show(WARMUP_FILE)[:WARMUP_CHARS],
                "n_predict": 64, "cache_prompt": False, "stream": True})

    parent = Conversation("parent", s["task"], Text(code), rng, s)
    emit(parent, "first")
    rounds(parent, 10, "small", "append_small")
    rounds(parent, 1, "page", "append_page")
    rounds(parent, 8, "small", "append_small")

    # a sub-agent takes the slot in the middle of the parent's turn
    parent.call("spawn_agents", {"task": s["sub"]})
    sub = Conversation("sub", s["sub"] + " Answer with a short list.", Text(code, len(code) // 2), rng, s)
    emit(sub, "sub_first")
    rounds(sub, 1, "page", "sub_page")
    rounds(sub, 4, "small", "sub_small")
    parent.result(s["sub_result"] + parent.code.take(1200))
    emit(parent, "parent_resume")

    # enough pages for the history cut to move twice
    for n_small in (10, 8, 6, 4):
        rounds(parent, 1, "page", "append_page")
        rounds(parent, n_small, "small", "append_small")

    # the chat-topic request: another prompt, no tools
    out.append({"_label": "topic", "_conv": "topic", "model": "local", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 24,
                "messages": [{"role": "system", "content": "You label chats. Reply with one topic of at most three words and nothing else."},
                             {"role": "user", "content": parent.msgs[0]["content"] + "\n\n" + prose[20000:20900]}]})

    parent.msgs.append({"role": "assistant", "content": s["turns"][0][0]})
    parent.msgs.append({"role": "user", "content": s["turns"][0][1]})
    emit(parent, "user_turn")
    rounds(parent, 2, "small", "append_small")

    # the tool history at the end of the system text has new counts after a turn that made edits
    parent.msgs.append({"role": "assistant", "content": s["turns"][1][0]})
    parent.msgs.append({"role": "user", "content": s["turns"][1][1]})
    system = system_text(prose, 139)
    emit(parent, "system_changed")
    rounds(parent, 1, "small", "append_small")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--session", type=int, default=1, choices=sorted(SESSIONS))
    args = ap.parse_args()

    reqs = build(args.seed, args.session)
    data = "".join(json.dumps(r) + "\n" for r in reqs).encode("utf-8")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(data)

    print(f"{len(reqs)} requests, {len(data) / 1e6:.1f} MB, sha256 {hashlib.sha256(data).hexdigest()}")
    labels = {}
    for r in reqs:
        labels[r["_label"]] = labels.get(r["_label"], 0) + 1
    print("labels: " + ", ".join(f"{k} {v}" for k, v in labels.items()))
    chat = [sum(est_tokens(m) for m in r["messages"]) for r in reqs if "messages" in r]
    print(f"estimated prompt tokens (chars / 4, without tools): {min(chat)} to {max(chat)}")


if __name__ == "__main__":
    main()
