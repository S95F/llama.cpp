# STATE

Restart checkpoint. Read this first in every session.

| | |
|---|---|
| Status | `COMPLETE` - iteration 8 complete; iteration 9 not started |
| Iteration | 8 (EXP-0008) complete |
| Experiment ID | EXP-0008 (R14a pinned slot maps, the ClassLRU arm, the configuration log), **Reject** / **Adopt** |
| Phase | idle; the next `go` starts iteration 9 |
| Branch | `moe-gpu-optimize` |
| Last code commit | the EXP-0008 commit (iteration 8), on the merge of upstream `0da2b846c` |
| Upstream base | `0da2b846c`, merged 2026-12-14 (was `08cd108a1` via `f57909ecf`); the router did not move, B1's `cddaa915a` references and the four traces stand |
| Build | rebuilt 2026-12-14 from the EXP-0008 tree (comment-only edits after the gate build) |
| Tree | clean after the EXP-0008 commit |

## Last completed iteration

**Iteration 8, EXP-0008, 2026-12-14**, the improvement step of the
`0da2b846c` sync. A read-only workflow shortlisted changes to the fork's own
code; three were built and measured.

- **Reject R14a, the slot maps in pinned memory** (code removed). Their upload
  stopped waiting (28 to 0.8 us), but the GPU then waited as long for the
  host: warm +1.0 to +2.5 ms per token in both reps, busy time equal, B2 +1.1%
  inside the spread. The host's lead over the GPU is only 33 to 57 us per
  layer (Finding 15, Q22). R14b (one sync less) not run, bounded at 0.4 to 0.8
  ms per token.
- **Adopt `LLAMA_MOE_CACHE_POLICY=classlru`** (opt-in): upstream's ClassLRU
  planned on the host, exact against its tuning-script port at seven sizes.
  On four prompts it **beats the shipping SLRU from 586 MiB up** (+0.2 to +5.0
  points; +0.38 to +2.16 at 2048) and loses at 256 and 384 MiB (Finding 14).
  The default is unchanged; R22 (the hybrid) needs the user's decision.
- **Adopt the configuration log** (`impl: env ...` and a policy line per
  group) and `moe-bench/env.sh`, sourced by `check-correctness.sh`.
- Gate: B1 14 of 14 exact; B3 19 of 19; test-backend-ops MUL_MAT_ID, test-moe-
  cache-ops and test-llama-archs (`qwen35moe`, `deepseek2`, registration off
  and on) all pass. A three-lens review with a verifier per lens found no
  functional defect; its comment and harness findings were fixed.

## Previous step: the merge of upstream `0da2b846c` (2026-12-14)

379 upstream commits merged on top of `0f2b8b12a` (tag
`pre-upstream-merge-2026-12-14`). 18 conflict hunks, all in the MoE cache,
resolved from a read-only mapping of both sides: the fork's policy everywhere;
upstream's lookup within the graph (ClassLRU on the device) kept as dead code
(`in_graph = false`); the fork's `pin_host_experts` the only code that
registers host memory (explicit `GGML_CUDA_REGISTER_HOST` opt-in, although the
backend now allows registration by default on Windows); upstream's direct-I/O
reader opt-in (`LLAMA_MOE_CACHE_DIRECT_IO=1`, never for a range with a pinned
byte). Paused once for a game before the runs. Checked in
`research/results/baseline/rebase-0da2b846c/` before committing:

- **Router check passed**: all 14 B1 rows identical to the `cddaa915a`
  references, and the 2048 MiB selection trace equal on both builds at all
  10201 lookups.
- **B3 17 of 17**, three new direct-I/O rows included; the 15 outputs with a
  pre-merge counterpart are byte-identical to the `08cd108a1` check's.
- test-backend-ops MUL_MAT_ID 1575 of 1575; test-moe-cache-ops 14 of 14;
  test-llama-archs `qwen35moe` 3 of 3 and `deepseek2` 6 of 6 (its three MoE
  cache cases included), each with registration off and on.
- **Decode: no change detected** (runs 2-8 +0.5%; the first run sat apart
  again, high). The CUDA0 compute buffer grew from 501 to 537 MiB.
- A four-lens read-only review with a skeptic per finding (`review.md`): one
  copy-log gap fixed before the check; the direct-I/O reader skips ranges that
  touch a page-rounded pinned edge, by design.

## Earlier: iteration 7

**Iteration 7, EXP-0007, 2026-11-01: Adopt** the opt-in
`LLAMA_MOE_PREFETCH=2`: after the router read-back, one `QueryWorkingSetEx`
call per layer drops the missed experts' host ranges already in the working
set, and one `PrefetchVirtualMemory` call reads the rest before the copies.
`=1` prefetches every missed range that is not fully pinned. A copy log
(`LLAMA_MOE_COPY_LOG`) records every upload and prefetch. 19 traced runs at
2048 MiB (a warm-up and nine arms by two reps, mirror order), the model evicted and
about 19968 MiB available at launch, held by a balloon (19880 to 20028;
18944 for `prof-lo`).

- **Gate G (CPU only) passed**: cold, one prefetch call plus the copies took
  0.24 to 0.32 of the faulting copies' time; over resident pages it is pure
  cost (0.12 to 0.16 us per page; 0.20 to 0.26 from standby).
- **H2 holds: mode 2 under the profile is 2.59 ms (6.2%) faster warm** (-2.60,
  -2.57), 4.29 ms (9.7%) over tokens 3-1022; under address order -1.74 (-3.9%).
  Mode 1 gains 0.96 under the profile and loses 2.03 under address order (it
  prefetches 112 MiB of mostly resident pages per pass).
- **H3 holds: cold and unpinned, mode 1 is 12.91 ms (16.5%) faster** over
  tokens 3-126, fault wait (slow-copy plus no-API idle) cut to 0.42.
- **H1 falsified, and Q18 settled differently than assumed**: 99.9% of the
  slow pageable copies are an expert's first read since the load; re-reads
  essentially never fault. Whether a first read faults depends on the expert's
  place in the file: the last 2.1 GiB never stayed resident after the load,
  and the head is lost in file order as the run's own memory grows (not the
  balloon). The profile faults more per pageable copy because more of its
  remainder is not yet read (composition, 103% of the gap over tokens 3-1022).
  EXP-0006's "pages leave RAM between uses" was wrong. New Q21, R20, R21 (the GPU-uploaded
  tensors' pages stay mapped after the load).
- **H4 holds**: 1 GiB less headroom, prefill +0.52 and +0.64 s, slow copies
  per token +1.30 and +1.28 over tokens 3-1022, +0.93 ms per token warm.
- Outputs identical in every run; B3 14 of 14. `GGML_CUDA_REGISTER_HOST=1` was
  found in the user's environment and is now controlled in every harness
  (ENVIRONMENT.md); B3 rerun with it exported as 0.
- Reviewed adversarially before the runs (five findings fixed) and after
  (summarized in EXP-0007.md; the records stayed in the session's workflow
  log). The post-run review rewrote the fault mechanism (file position, not
  the balloon) and added caveats (load-phase RAM dips the floor check cannot
  see, H3's fast-copy idle); no verdict changed.

**Side effect for the user:** the evictions and the balloon pushed other
processes' memory to the pagefile again; desktop apps may page back in slowly
for a while.

## Earlier: the merge of upstream `08cd108a1` (2026-12-02)

222 upstream commits; two conflicts, both mechanical (the cache's tensor count
with upstream's new quant scales, and the moe-cache-tune.py trace variable).
Checked in `research/results/baseline/rebase-08cd108a1/` before committing:

- **Router check passed**: all 14 B1 rows identical to the `cddaa915a`
  references; the traces stay valid.
- **B3 14 of 14**, all 15 outputs byte-identical to the `10c477876` check's.
- test-backend-ops MUL_MAT_ID 1099 of 1099. Buffer sizes unchanged.
- **Decode: no change detected** (runs 2-8 +1.8%, inside the 2.6% spread;
  the first run sat apart again).
- A five-reviewer read-only review of the merged tree found nothing
  (`review.md`): ggml and the graph code are identical to upstream, quant
  scales are uploaded on every slot fill of the fork's policy, and the
  scheduler's new async input copies skip host weights.

## Earlier: the upstream merge check of `10c477876` (2026-11-25)

Merge `10c477876` of upstream `cddaa915a`, keeping the branch's eviction policy
over upstream's ClassLRU (#31233), checked in
`research/results/baseline/rebase-10c477876/`:

- **Router check failed: the router moved.** B1 at 2048 MiB is 60.25% /
  59733.91 MiB, not 61.38%; cache-off output differs too. B1 re-recorded at
  seven sizes in both arms (BENCHMARKS.md); the branch's gain below the
  crossover is unchanged in size. The four traces were re-collected and the
  simulator is exact on each, which also rules out the policy port.
- **B3 14 of 14** after the online pinning row went from 15000 to 14000 MiB:
  at 15000 a kernel launch failed with CUDA out of memory, at the ~15 GiB WDDM
  pinned budget, and the pre-merge build fails the same way at 15200
  (`b3_note.txt`).
- test-backend-ops MUL_MAT_ID 1077 of 1077. Buffer sizes unchanged.
- **Decode: no change detected** (2048 MiB, ABBA/BAAB, blocks -5.0% and
  -0.2%; the -5.0% is the first run alone).
- Two build breaks fixed (ENVIRONMENT.md): `nvml.h` copied into the 12.6
  toolkit, and a one-line MSVC 19.29 workaround (`a1eeac9f3`).
- Docs no longer call `LLAMA_MOE_CACHE_SAMPLE=0` the upstream arm.

## Earlier: the upstream merge check of `2ca33f0d7` (2026-10-31 to 11-01)

Merge `2ca33f0d7` of upstream `a91eab67d` (120 commits) checked: B1 exact, B3
11 of 11 byte-identical across the merge, test-backend-ops MUL_MAT_ID and
MUL_MAT_VEC_FUSION all pass, decode no change detected (B2 protocol, ABBA).
Paused once for a game. Detail in
`research/results/baseline/rebase-2ca33f0d7/` and the previous STATE in git.

## Protocol

One user authorization (`go`) = exactly one iteration:

Research -> Plan -> Code -> check for running games -> Benchmark and test ->
Evaluate -> Document -> Commit -> STOP.

The game check happens after implementation and before any resource-intensive
run. If a game is found: save state here, tell the user, stop everything, do not
recheck, and do not resume when the game closes. `go` while paused resumes and
overrides the check.

## Environment facts needed to run anything

**Running a binary** needs the CUDA 12.6 runtime first on `PATH`; the system CUDA
is 13.2 and binaries otherwise exit with `0xC0000135` and no output:

```sh
export PATH="/c/Users/steve/cuda126/bin:$PATH"
```

**Building** additionally needs the MSVC environment, or every file fails with
`C1083: Cannot open include file: 'stdbool.h'`:

```powershell
$vc = 'C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$cm = 'C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
cmd /v:on /c "call `"$vc`" >nul 2>&1 && set `"PATH=C:\Users\steve\cuda126\bin;!PATH!`" && `"$cm`" --build build --target llama-bench llama-completion"
```

**Tracing** uses Nsight Systems 2025.6.3, not on `PATH`; BENCHMARKS.md B7 has the
command and `research/results/experiments/EXP-0004/long_runs.sh` the harness.
Captures go to `C:\nsys\` (outside git).

Python is 3.13.1 at `/c/Python313/python`. Model:
`C:\code\Codey\models\qwen3.6-35b\Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`. See
ENVIRONMENT.md.

## Exact next action on `go`

Choose iteration 9 from ROADMAP priority 1, re-checked against the results:

- **R22 (needs the user's decision first):** ClassLRU above one token's
  experts, the SLRU's sampled victim below. EXP-0008 measured ClassLRU ahead
  on all four prompts from 586 MiB up and behind at 256-384. Ask the user
  whether the default may change (they kept SLRU at the `10c477876` merge);
  then a per-group rule in place of the variable, B1 on four traces (hardware
  for `prompt`, replay for b, c, d), B3, and B2 at 2048 MiB against SLRU.
- **R12b (cheap, decides the default):** the probed prefetch where it has not
  run: unpinned cold (128 tokens, `pg-pq` against `pg-pf` and `pg`), unpinned
  warm (1024 tokens), profile pinning at 15000 MiB, and the story prompt
  (`prompt_ood.txt`) under the profile. EXP-0007's `runs.sh` with new arms;
  add a pageable mode-2 row to B3. If mode 2 never loses, make it the default
  whenever the cache serves pageable experts (Windows), and say so in the PR
  notes.
- **Q21 then R21 (cheap measurement first):** right after the load, query
  whether the pages of the non-expert tensors uploaded to the
  GPU (2.0 GiB, kept mapped after the load on every OS; on Windows nothing of
  the file is unmapped) are in the working set, and map
  what of the file is resident at load, prefill and every 128 passes. If the
  non-expert pages are resident, release them (R21) and rerun `prof` and
  `prof-pq`: the tail should stay resident and the head front move later.
- **R20 (code):** read the lost pageable experts off the decode thread. Target:
  mode 2's 0.87 ms per token of blocking reads warm, 3.1 ms over tokens
  3-130. Bounded by the RAM budget; after Q21.
- R14: its pinned-map half was rejected in EXP-0008; the sync half is bounded
  at 0.4 to 0.8 ms per token and should first check the host's lead (Q22).

If the user prefers no new code: R12b alone, or R19's microbenchmark, or Q20's
llama-bench rep checks (now with `GGML_CUDA_REGISTER_HOST` set explicitly).

## Pending benchmark commands

None queued. `research/results/experiments/EXP-0008/runs.sh` is the light
timeline harness (env.sh, eviction, Nsight, no balloon) with `analyze.py`;
`gate.sh` runs B1 with the ClassLRU arm, B3 and the tests; `policy4.sh` the
four-prompt policy comparison. `research/results/experiments/EXP-0007/runs.sh`
is the full timeline harness (clears the cache variables, balloon at two levels, eviction,
watchdog, typeperf, Nsight, selection trace and copy log; captures in
`C:/nsys/exp0007`), `attrib.py` the fault attribution and `analyze.py` the
pre-registered analysis. Run the correctness gate with
`PIN_PROFILE=C:/nsys/exp0005/profile_bcd.csv` to include profile pinning and
the profile-prefetch rows.
