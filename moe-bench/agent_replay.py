"""Replay request bodies against a llama-server and record what each one cost (research/BENCHMARKS.md B8).

    python moe-bench/agent_replay.py --requests session.jsonl --out run.jsonl \
        --server build/bin/llama-server.exe --log server.txt -- -m model.gguf -ngl 99 --port 18436

With --server it starts that binary with the arguments after "--", waits until it is ready and stops it at the end.
Without it, it uses the server that already answers at --url.

Each line of --requests is one request body (agent_session.py writes them). Keys that start with "_" are not sent:
"_label" and "_conv" group the summary, "_endpoint" replaces /v1/chat/completions.
Times come from the server's own "timings"; the wall time and the time to the first streamed text are measured here.
"""
import argparse
import ctypes
import http.client
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

WINDOWS = os.name == "nt"


class MemCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


class MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory(pid):
    # MiB: system RAM available, and the server's working set and private bytes
    if not WINDOWS:
        return {}
    k32 = ctypes.windll.kernel32
    st = MemStatus()
    st.dwLength = ctypes.sizeof(st)
    k32.GlobalMemoryStatusEx(ctypes.byref(st))
    out = {"avail_mib": st.ullAvailPhys >> 20}
    if pid:
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, pid)
        if h:
            pmc = MemCounters()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(ctypes.c_void_p(h), ctypes.byref(pmc), pmc.cb):
                out.update(ws_mib=pmc.WorkingSetSize >> 20, private_mib=pmc.PrivateUsage >> 20)
            k32.CloseHandle(ctypes.c_void_p(h))
    return out


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        return {"gpu_used_mib": int(out[0]), "gpu_util": int(out[1])}
    except Exception:
        return {}


def get_json(url, path, timeout=5):
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, (json.loads(body) if body else None)
    finally:
        conn.close()


def start_server(exe, args, log, url, timeout):
    # a console and a process group of its own (CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP), which stop_server needs for Ctrl+Break
    logf = open(log, "wb")
    proc = subprocess.Popen([exe] + args, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            creationflags=0x08000200 if WINDOWS else 0)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with code {proc.returncode} while loading, see {log}")
        try:
            if get_json(url, "/health", 3)[0] == 200:
                return proc, time.perf_counter() - t0
        except OSError:
            pass
        time.sleep(0.25)
    proc.kill()
    raise RuntimeError(f"the server was not ready after {timeout} s, see {log}")


def stop_server(proc):
    # Ctrl+Break lets the server free its context, so the MoE cache logs its totals
    if WINDOWS:
        k32 = ctypes.windll.kernel32
        k32.FreeConsole()
        if k32.AttachConsole(proc.pid):
            k32.GenerateConsoleCtrlEvent(1, proc.pid)
            k32.FreeConsole()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                pass
    else:
        proc.send_signal(2)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            pass
    if proc.poll() is None:
        proc.terminate()
        proc.wait(30)
        return "killed"
    return "clean"


def send(url, endpoint, body):
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    rec = {"ttft_ms": None, "n_chars": 0}
    data = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    try:
        conn.request("POST", endpoint, data, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        rec["status"] = resp.status
        if resp.status != 200:
            rec["error"] = resp.read().decode("utf-8", "replace")[:2000]
            return rec
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            obj = json.loads(line[5:])
            if "error" in obj:
                rec["error"] = json.dumps(obj["error"])[:2000]
            if "timings" in obj:
                rec["timings"] = obj["timings"]
            if obj.get("usage"):
                rec["usage"] = obj["usage"]
            # a chat chunk has choices, a /completion chunk has content
            text = obj.get("content") or ""
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                text += (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                for call in delta.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    text += (fn.get("name") or "") + (fn.get("arguments") or "")
                if choice.get("finish_reason"):
                    rec["finish_reason"] = choice["finish_reason"]
            if text:
                if rec["ttft_ms"] is None:
                    rec["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                rec["n_chars"] += len(text)
    finally:
        rec["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        conn.close()
    return rec


def log_timings(log):
    # the server's own lines per task, in the order the tasks started: a reply that fails to parse comes without "timings"
    tasks = {}
    order = []
    pat = re.compile(r"id\s+\d+ \| task (\d+) \| +(prompt eval time|eval time|stop processing)[^0-9]*([0-9.]+)(?: ms /\s*(\d+) tokens)?")
    for line in open(log, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        tid = int(m.group(1))
        if tid not in tasks:
            tasks[tid] = {}
            order.append(tid)
        if m.group(2) == "prompt eval time":
            tasks[tid].update(prompt_ms=float(m.group(3)), prompt_n=int(m.group(4)))
        elif m.group(2) == "eval time":
            tasks[tid].update(predicted_ms=float(m.group(3)), predicted_n=int(m.group(4)))
        else:
            tasks[tid]["n_tokens_end"] = int(float(m.group(3)))
    out = []
    for tid in order:
        t = tasks[tid]
        if {"prompt_n", "predicted_n", "n_tokens_end"} <= t.keys():
            t["cache_n"] = t.pop("n_tokens_end") - t["prompt_n"] - t["predicted_n"]
            t["from_log"] = True
            out.append(t)
        else:
            out.append(None)
    return out


def fit_line(points):
    # least squares y = a + b*x
    n = len(points)
    if n < 3:
        return None
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for _, y in points)
    ss_res = sum((y - a - b * x) ** 2 for x, y in points)
    return {"n": n, "intercept_ms": round(a, 1), "ms_per_token": round(b, 4), "r2": round(1 - ss_res / ss_tot, 3) if ss_tot else None}


def summarize(recs, n_ubatch):
    rows = {}
    order = []
    for r in recs:
        t = r.get("timings")
        if not t:
            continue
        if r["label"] not in rows:
            rows[r["label"]] = {"n": 0, "read_tokens": 0, "reused_tokens": 0, "read_s": 0.0, "gen_tokens": 0, "gen_s": 0.0, "other_s": 0.0}
            order.append(r["label"])
        row = rows[r["label"]]
        row["n"] += 1
        row["read_tokens"] += t["prompt_n"]
        row["reused_tokens"] += t.get("cache_n", 0)
        row["read_s"] += t["prompt_ms"] / 1000
        row["gen_tokens"] += t["predicted_n"]
        row["gen_s"] += t["predicted_ms"] / 1000
        row["other_s"] += (r["wall_ms"] - t["prompt_ms"] - t["predicted_ms"]) / 1000

    total = {k: sum(row[k] for label, row in rows.items() if label != "warmup") for k in next(iter(rows.values()))} if rows else {}
    if total and total["read_s"] + total["gen_s"] > 0:
        total["read_share"] = round(total["read_s"] / (total["read_s"] + total["gen_s"] + total["other_s"]), 3)
        total["read_tok_s"] = round(total["read_tokens"] / total["read_s"], 1) if total["read_s"] else None
        total["gen_tok_s"] = round(total["gen_tokens"] / total["gen_s"], 2) if total["gen_s"] else None

    # a read that fits one ubatch (the server reads the last 4 tokens apart): time against tokens
    one = [(r["timings"]["prompt_n"], r["timings"]["prompt_ms"]) for r in recs
           if r.get("timings") and r["label"] != "warmup" and 36 < r["timings"]["prompt_n"] <= n_ubatch + 4 and r["timings"].get("cache_n", 0) > 0]

    # tokens of a conversation's previous prompt that this request read again
    lost = []
    last = {}
    for r in recs:
        t = r.get("timings")
        if not t:
            continue
        prev = last.get(r["conv"])
        if prev is not None and prev - t.get("cache_n", 0) > 64:
            lost.append({"i": r["i"], "label": r["label"], "prev_prompt_tokens": prev, "reused": t.get("cache_n", 0), "read": t["prompt_n"], "read_s": round(t["prompt_ms"] / 1000, 2)})
        last[r["conv"]] = t["prompt_n"] + t.get("cache_n", 0)

    for row in list(rows.values()) + [total]:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 3)
    return {"by_label": {label: rows[label] for label in order}, "session": total, "one_ubatch_fit": fit_line(one), "reread": lost}


def print_summary(s):
    print(f"{'label':16s} {'n':>3s} {'read tok':>9s} {'reused':>9s} {'read s':>8s} {'gen tok':>8s} {'gen s':>8s} {'other s':>8s}")
    for label, row in list(s["by_label"].items()) + [("session", s["session"])]:
        if row:
            print(f"{label:16s} {row['n']:3d} {row['read_tokens']:9d} {row['reused_tokens']:9d} {row['read_s']:8.2f} {row['gen_tokens']:8d} {row['gen_s']:8.2f} {row['other_s']:8.2f}")
    t = s["session"]
    if t:
        print(f"session without the warm-up: reading is {100 * t['read_share']:.1f}% of the time, {t['read_tok_s']} tok/s read, {t['gen_tok_s']} tok/s generated")
    if s["one_ubatch_fit"]:
        f = s["one_ubatch_fit"]
        print(f"reads of one ubatch: {f['intercept_ms']} ms + {f['ms_per_token']} ms per token (n = {f['n']}, r2 = {f['r2']})")
    for x in s["reread"]:
        print(f"request {x['i']} ({x['label']}): reused {x['reused']} of {x['prev_prompt_tokens']} tokens, read {x['read']} in {x['read_s']} s")


def main():
    argv = sys.argv[1:]
    server_args = []
    if "--" in argv:
        server_args = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True, help="one JSON record per request; the summary goes to <out>.summary.json")
    ap.add_argument("--url", default=None, help="default http://127.0.0.1:<--port of the server arguments, or 8080>")
    ap.add_argument("--server", default=None, help="llama-server binary to start with the arguments after --")
    ap.add_argument("--log", default=None, help="file for the output of --server")
    ap.add_argument("--start-timeout", type=float, default=600)
    ap.add_argument("--max-tokens", type=int, default=512, help="upper limit for max_tokens of every chat request")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-ubatch", type=int, default=None, help="default: -ub of the server arguments, or 512")
    args = ap.parse_args(argv)

    def server_arg(names, default):
        for name in names:
            if name in server_args:
                return server_args[server_args.index(name) + 1]
        return default

    url = args.url or f"http://127.0.0.1:{server_arg(['--port'], '8080')}"
    n_ubatch = args.n_ubatch or int(server_arg(["-ub", "--ubatch-size"], "512"))
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists, results are never overwritten")

    reqs = [json.loads(line) for line in open(args.requests, encoding="utf-8") if line.strip()]
    info = {"requests": args.requests, "url": url, "max_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed,
            "server": args.server, "server_args": server_args, "start": {**memory(None), **gpu()}}

    proc = None
    if args.server:
        try:
            get_json(url, "/health", 2)
            sys.exit(f"something already answers at {url}")
        except OSError:
            pass
        args.log = args.log or args.out + ".server.txt"
        proc, load_s = start_server(args.server, server_args, args.log, url, args.start_timeout)
        info["load_s"] = round(load_s, 1)
    pid = proc.pid if proc else None

    recs = []
    try:
        props = get_json(url, "/props")[1] or {}
        info["build_info"] = props.get("build_info")
        info["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
        info["loaded"] = {**memory(pid), **gpu()}

        with open(args.out, "x", encoding="utf-8") as out:
            for i, req in enumerate(reqs):
                body = {k: v for k, v in req.items() if not k.startswith("_")}
                endpoint = req.get("_endpoint", "/v1/chat/completions")
                if "messages" in body:
                    body["max_tokens"] = min(args.max_tokens, body.get("max_tokens", args.max_tokens))
                body["temperature"] = args.temperature
                body["seed"] = args.seed
                rec = {"i": i, "label": req.get("_label", ""), "conv": req.get("_conv", ""), "request_chars": len(json.dumps(body))}
                rec.update(send(url, endpoint, body))
                rec["t_end"] = round(time.time(), 3)
                rec.update(memory(pid))
                recs.append(rec)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                t = rec.get("timings") or {}
                print(f"{i:3d} {rec['label']:15s} reused {t.get('cache_n', 0):6d} read {t.get('prompt_n', 0):6d} in {t.get('prompt_ms', 0) / 1000:6.2f} s, "
                      f"gen {t.get('predicted_n', 0):4d} in {t.get('predicted_ms', 0) / 1000:5.2f} s, wall {rec['wall_ms'] / 1000:6.2f} s, ws {rec.get('ws_mib', 0)} MiB", flush=True)
                if rec.get("status") != 200:
                    print(f"request {i} failed: {rec.get('status')} {rec.get('error')}", file=sys.stderr)
                    break
        info["end"] = {**memory(pid), **gpu()}
    finally:
        if proc:
            info["server_stop"] = stop_server(proc)

    # one task per request, when this run started the server
    missing = [r for r in recs if "timings" not in r]
    if missing and proc:
        from_log = log_timings(args.log)
        for r in missing:
            if r["i"] < len(from_log) and from_log[r["i"]]:
                r["timings"] = from_log[r["i"]]
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        info["timings_from_log"] = [r["i"] for r in missing if "timings" in r]

    summary = summarize(recs, n_ubatch)
    summary["info"] = info
    Path(args.out + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print_summary(summary)


if __name__ == "__main__":
    main()
