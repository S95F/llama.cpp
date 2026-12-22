# STATE

Restart checkpoint. Read this first in every session.

| | |
|---|---|
| Status | `COMPLETE` - iteration 13 complete on 2026-12-20; iteration 14 not started. Iterations 11, 12 and 13 were committed on 2026-12-21, on the user's word |
| Iteration | 13 (EXP-0013) complete |
| Experiment ID | EXP-0013 (R32: the server keeps its own pin profile, `LLAMA_MOE_PIN_COUNTS`), **Adopt**; the new build and the variable are live in Codey since 2026-12-21 |
| Phase | idle; the next `go` starts iteration 14 |
| Branch | `moe-gpu-optimize` |
| Last code commit | the EXP-0013 commit (iteration 13: `LLAMA_MOE_PIN_COUNTS` in `src/llama-moe-cache.cpp`), on the EXP-0012 commit. Before it: the EXP-0009 commit (iteration 9) |
| Upstream base | `0da2b846c`, merged 2026-12-14 (was `08cd108a1` via `f57909ecf`); the router did not move, B1's `cddaa915a` references and the four traces stand |
| Build | `llama.dll`, `llama-server` and `llama-completion` rebuilt 2026-12-20 21:35 local from the tree of the EXP-0013 commit before it was committed (`a3fffc31e` plus the patch; build 13361, MSVC 19.29); `llama-bench.exe` is from 2026-12-14 and loads the new `llama.dll`. Codey's deploy binary (`C:/code/llama.cpp-moe-bin/llama-server.exe`) is `b1498-0be1facff` since 2026-12-21 07:46: `683d57ca0` plus a test-only commit, so it has the patch. The one before it (`b1494-dd13a9889`) is kept in `C:/code/llama.cpp-moe-bin-dd13a9889` |
| Tree | clean after the commits of EXP-0011, EXP-0012 and EXP-0013, one each on `a3fffc31e` (EXP-0010): the record and results of EXP-0011; those of EXP-0012 with `moe-bench/agent_session.py` (session 2); those of EXP-0013 with `src/llama-moe-cache.cpp` (`LLAMA_MOE_PIN_COUNTS`), `moe-bench/env.sh` and `moe-bench/check-correctness.sh` (two B3 rows). The shared files of `research/` for all three iterations are in the EXP-0013 commit. On 2026-12-22 the notes were corrected for what Codey runs, with `docs/moe-cache.md` and the `deploy` path of `EXP-0013/run.sh`; no code changed |

## Last completed iteration

**Iteration 13, EXP-0013, 2026-12-20: Adopt** R32, the patch.
B3, a learning launch, a kill test and ten timed launches of B8 at night on a
`llama-server` built from this tree. Nothing of Codey's was changed.

- **`LLAMA_MOE_PIN_COUNTS=<file>`** (`src/llama-moe-cache.cpp`, 139 lines
  added, 15 removed): the cache pins by the counts in the file at the load,
  adds the selections of every batch of 8 tokens or fewer, and writes the
  file every 1,024 such batches and at teardown through `<file>.tmp` and a
  rename. A file whose layers do not match the model is not used. No decay.
  Ignored with `LLAMA_MOE_PIN_ONLINE` and without `GGML_CUDA_REGISTER_HOST`.
- **Why it saves while running (level 2):** Codey stops its server with a
  hard kill (`C:/code/Codey/src/provider/serverproc.rs`: `taskkill /T /F`,
  then `child.kill()`), so nothing written at exit is ever written.
- **Exact, and safe under a kill (H1, H2):** after session 2 the file equals
  its trace expert by expert (2,488,000 selections in 7,580 small batches).
  A server killed with `taskkill /F` after 1,651 small batches left a whole
  file with the first 1,024, and it loaded at the next start.
- **The gain (H3, H4):** on the counts of session 2, B8 generates 4.7%
  faster per token than the default pinning (-4.2, -4.9, -4.9%), as with the
  trace of session 2 as the profile (-4.4%); reads -0.3%; reading and
  generation together 2.6% shorter. References 1.1% apart (Finding 21).
- **B3 24 of 24** with two new rows (H5).
- **H6 fails by its rule:** the one launch of Codey's deploy binary was 0.2%
  (generation) and 0.5% (reading) under the fastest of the four references
  of the new build. One launch; not settled either way (Q31). Against that
  launch the counts still generate 3.9% faster.
- **Applied for Codey on 2026-12-21:** the new build in place of the deploy
  binary, and `LLAMA_MOE_PIN_COUNTS`. The variable was in the user environment
  at first and is in the `env` of Codey's server entry since 2026-12-22.
- Deviations, all in the record: paused once at the game check (the user
  said `go`); H2 judged by the trace because the server's log at `-lv 4`
  has no debug line of the library; the kill fell in the second save
  interval, not later; two checks on saved files and `others.py` were not
  planned. `alpaca.exe` was running at 21:38 and at no launch from 21:58 on;
  nothing here stopped it.
- **New tools:** `EXP-0013/run.sh` (arms `ref*`, `counts*`, `prof*`,
  `deploy*`, `learn2`, `kill2`), `check_counts.py`, `others.py`,
  `compare.py`.

## Earlier: iteration 12

**Iteration 12, EXP-0012, 2026-12-16: Adopt** R31 as a measurement. 15
launches of B8 on Codey's deploy binary by day (one to record a trace, nine
planned, five added). No llama.cpp source file changed, and nothing of
Codey's was changed.

- **A pinning profile carries from one coding session to another.** With
  `LLAMA_MOE_PIN_PROFILE` set to a trace of session 2 (another task on other
  files), B8 generates 4.4% faster per token than with the default pinning
  (4.8% with a third launch), against 5.6% (5.9%) with B8's own trace and
  1.8% (1.9%) with a trace of prose. Reads are unchanged by the two coding
  profiles; a session is about 2% shorter. H1 to H4 hold by their rules
  (Finding 20).
- **Coverage ranks profiles offline** (`EXP-0012/coverage.py`): the share of
  a session's selections on experts the profile pins. 81.9, 79.3 and 52.9%
  on B8 for the three profiles, 41.8% by default. The order held in every
  reading; the rule's numbers are not shown to its 1.5 points, because the
  references were 4.9% apart.
- **Proposed to the user, then replaced by R32 (EXP-0013):** a profile of
  Codey's own traffic (one session traced with `LLAMA_MOE_CACHE_TRACE`). The
  server now keeps its own profile.
- **The day's spread was twice EXP-0011's** with no window drawing: the
  first four launches paged two to four times as much as the later ones,
  cause not found. Deviations, all in the record: five launches added after
  the first results, one of them spoiled when the user came back (a
  compiler and the Codey window) and not repeated; three other readings of
  the gains printed apart from the verdicts; a sampler of the processes'
  memory added for the last block.
- **New tools:** `agent_session.py --session 2 --seed 2` (session 1 keeps
  B8's bytes), `EXP-0012/run.sh` (arms `ref*`, `own*`, `other*`, `prose*`,
  `trace2`), `coverage.py`, `compare.py`.

## Earlier: iteration 11

**Iteration 11, EXP-0011, 2026-12-16: Reject** R25 as a source of speed. 20
launches of B8 on Codey's deploy binary, one per setting, by day with the user
at the machine. No llama.cpp file changed, and nothing of Codey's was changed.

- **Nothing tested beats Codey's present settings by more than the day's
  spread** (three quiet references: 1.9% for reads, 2.1% for generation),
  except `-ub 4096`, which the card cannot carry.
- **`-ub 4096`** reads long prompts 23 to 29% faster (40% fewer bytes) and
  takes 575 MiB more of a card that has 0.3 GiB free. With the display still
  the session is 2.9 to 6.6% shorter; when the Codey window repainted, file
  pages took 32 to 83 s instead of 6.5. With the expert cache cut to 2,560
  MiB to pay for it: hit rate 57.56% against 61.84%, generation +6.3%, the sum
  -0.9% (Finding 18).
- **Of the decode wins one carries over** (Finding 19): the experts pinned by
  a profile of the session's own trace, generation -6.1% in one quiet launch
  (in sample; R31 tests another session's profile). The probed prefetch -1.5%
  (noise); online pinning 1 to 4% of generation for 5 to 13 s more on the
  first read; a pin cap of 10,240 MiB reads +5.0% and generation +4.8%.
- **`--cache-ram 2048`** keeps both restores and 1.8 GiB less private memory,
  with no change in time: in Codey's server arguments since 2026-12-21.
- **The desktop is in every measurement by day.** A repainting Codey window
  costs a request 6 to 30% of its reading at the usual settings. The plan's baseline (first
  and last launch) broke on it; the baseline became three later quiet
  references, and `compare.py` also compares on undisturbed requests. Other
  programs have 2.4 GiB committed on the card (Q28).
- Deviations, all in the record: nine unplanned launches (three more
  references, three repeats, three combinations), `combo` run on judgment, a
  leftover `nvidia-smi -l 2` beside the first six launches.
- **New tools:** `EXP-0011/run.sh` (arms with the desktop's GPU use and the
  memory logged beside them) and `compare.py`.

## Earlier: iteration 10

**Iteration 10, EXP-0010, 2026-12-15 to 16: Adopt** R24, a measurement: B8,
an agent session of 65 requests replayed on the server Codey runs (its deploy
binary and arguments). The user asked for a plan to make the fork faster for
Codey, then for its first step. No llama.cpp file changed.

- **New tools:** `moe-bench/agent_session.py` (the session, the same bytes on
  any tree) and `moe-bench/agent_replay.py` (starts the server, replays,
  records the server's timings and memory, stops it with Ctrl+Break);
  `EXP-0010/run.sh`, `summarize.py`, `batches.py`.
- **Reading is 46.5 to 46.8% of the session**, generation the rest at 23.3
  tok/s and a 61.89% hit rate (3,072 MiB). Four launches: token counts equal,
  reads within 1.6%, generation within 0.4%.
- **A read costs the bytes of its batches** (Finding 16): 81 tokens upload 7.0
  GiB and take 1.2 s, 2,048 tokens 14.4 GiB and 2.5 s; over 54 appends read s
  = 0.04 + 0.160 x GiB (r2 0.91). Half of the reading is appends of one batch.
  The cache's size and policy do not touch this.
- **What is read again** (Finding 17): an append loses 4 tokens; a cut move
  reads 9,652 to 12,837 tokens again, a changed system text 14,038 (20 s);
  the host prompt cache brings the parent back after a sub-agent in 46 ms but
  grew to 3.8 GiB of saves that mostly cannot be used again. H4 failed for
  one cut move: checkpoint thinning had removed the one at the user message.
- **Codey's speed check reads 20 repeated words** and so reads 1.8 times as
  fast as source code in the same launch (0.43 times the bytes). Reads of
  code are not faster than in November; the plan had said they were.
- **RAM:** the machine ran at a median of 0.5 to 0.6 GiB available.
- Paused once at the machine check (`alpaca.exe`, the user's trading system,
  on the GPU); the user said to run beside it, and it then used 0.0% of the
  GPU through every arm.
- Two arms (`words`, `lv4b`) were added after the planned three and are
  marked so. Not done: one real Codey session with `-lv 4` (needs the user).

## Earlier: iteration 9

**Iteration 9, EXP-0009, 2026-12-14 to 15: Adopt** R22, the hybrid as the
default eviction: a group with slots for one token's experts or more plans with
upstream's ClassLRU on the host, a smaller group with the sampled SLRU;
`LLAMA_MOE_CACHE_POLICY=slru` or `classlru` forces one (anything else warns and
uses the hybrid), and the load log gives each group's policy with its slots and
experts per token.

- B1 (`EXP-0009/gate.sh`): 32 of 32 hybrid traces exact group by group, four
  prompts at eight sizes; `slru` and `lru` 14 of 14 identical to the
  `cddaa915a` references. The hybrid ties at 256 to 586 MiB and wins on all
  four prompts at 645 to 2048 MiB (+0.2 to +5.0 points, 0.3 to 8.4% fewer bytes).
  **At 610 MiB it loses 0.84 points on `prompt_c`** (wins on the other three):
  the hypothesis fails there as worded (Finding 14, R23).
- Decode, no game: B2 at 2048 MiB +5.7% (blocks +5.2 and +6.3%); 1024 tokens at
  1024 MiB -5.0% per token (both blocks); at 2048 MiB not decided (the hybrid
  runs spread 46 to 57 ms, Q23). The first timing runs had Factorio running and
  are kept apart (`invalid_game/`).
- B3 22 of 22; test-backend-ops MUL_MAT_ID, test-moe-cache-ops and
  test-llama-archs pass. Two review workflows: no functional defect; their
  harness, warning, comment and doc findings fixed (among them the B1 and B2
  recipes, which set an empty `LLAMA_MOE_CACHE_SAMPLE` when `sample` was unset).
- Merge checks now run the router check with `LLAMA_MOE_CACHE_POLICY=slru`
  (`60.25% / 59733.91 MiB`); the default gives `62.27% / 56705.45 MiB`.

## Earlier: iteration 8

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

## Earlier: the merge of upstream `0da2b846c` (2026-12-14)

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

Choose iteration 14 from ROADMAP's Codey track, judged on B8 against
references run beside the arms (`EXP-0013/run.sh ref<n>`, `compare.py`),
four references or more, at night if the effect is under 3%:

- **R32 for Codey is done (2026-12-21):** Codey runs the new build with
  `--cache-ram 2048` and the counts file
  `C:/code/Codey/models/qwen3.6-35b/moe-pin-counts.txt`. The variable is in
  the `env` of the `qwen3.6-35b` entry of `C:/code/codey-user.config.json`,
  not in the user environment, so that no other program writes to the file.
  Runs on real counts use a copy of it.
- **Q31 (70 minutes, no user needed):** four launches each of `deploy*` and
  `ref*`, interleaved and mirrored, at night: is the new build as fast as
  the one before it with the variable unset. Codey's own comparison on
  2026-12-21 showed no difference (OPEN_QUESTIONS.md), so this is not urgent.
- **Q29's last step:** Codey has run with the variable set since 2026-12-21,
  so the counts file becomes a profile of real work. A launch of B8 on a copy of it
  gives its gain; `EXP-0012/coverage.py` needs a reader of the counts
  format to give its coverage offline.
- **Q28 / R30 (needs the user, may be the largest):** what of the card the
  desktop can give back. Ask the user which of these they will try: Remote
  Desktop without the hardware adapter, `codey-gui.exe` on the Radeon, the
  display on the board's output. Then the server's query at exit, the
  committed counters, and B8 with a window drawing: `-ub 4096` at the full
  cache, and a larger cache.
- **R26 (a) (if the user wants code now):** the tool history
  after the conversation instead of at the end of the system text: 18 s of
  B8's 212 s of reading and a 20 s wait per turn in use. It is a Codey change;
  `agent_session.py` can give that shape of the session first. (b) is a small
  server patch (about 7 s).
- **Q24 (cheap, decides R27):** B7's trace on two server requests, 300 and
  2,048 tokens of source text, with the copy log.
- **Q27 (offline, no GPU):** `C:/nsys/exp0011/trace_b8.csv` in `moe_sim.py`
  at 2,048 to 4,096 MiB, against 57.56% at 2,560 and 61.84% at 3,072.
- Before any arm: `nvidia-smi` for a few seconds and the GPU engines by
  process (ENVIRONMENT.md: `alpaca.exe`, `codey-gui.exe`), no game, Codey's
  server stopped, and no sampler left from the check (`tasklist`).
- To test a change to the fork on B8, build `llama-server` in this tree
  first (`--target llama-server`) and pass `SERVER=build/bin/llama-server.exe`.

Still open from EXP-0010: one real Codey session with `-lv 4`, to check the
synthetic session's mix. It needs the user: add `-lv 4` to the server
arguments in Codey's config for one session, then
`EXP-0010/batches.py`-style counts of its log (the log is
`%APPDATA%/codey/llm.server.18434.log`, overwritten at each start).

The choices recorded before the Codey review, now behind the Codey track:

- **R23 (offline first):** map the switch between ClassLRU and the SLRU near
  one token's experts. Port the C++ LCG into `moe_sim.py`'s sampled SLRU so
  that it is exact below the crossover, check it against EXP-0009's hardware
  SLRU traces (`C:/nsys/exp0009/gate`, `C:/nsys/exp0008/policy4`), then sweep
  the switch from 0.85 to 1.2 tokens' worth on four traces with one held out.
- **Q23 (cheap):** the spread of the hybrid's 1024-token runs at 2048 MiB, with
  the copy log and hard-fault counts.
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

None queued. `research/results/experiments/EXP-0013/run.sh [arm ...]` runs B8 on a server built from this tree (`SERVER` to change it; arms `ref*`, `counts*` on a copy of the seed counts, `prof*` with session 2's trace, `deploy*` on Codey's binary; `learn2` records session 2's counts and trace, `kill2` kills the server after 25 requests; it never overwrites an arm) and logs the 3D engine of every process beside it; `compare.py <arms>` gives EXP-0011's tables and the verdicts, `check_counts.py <counts> <trace> [--passes N] [--minus <counts>]` compares a counts file with a trace, `others.py <arms>` lists the other programs on the 3D engine. `research/results/experiments/EXP-0012/run.sh [arm ...]` runs B8 with a pin profile (arms `ref*`, `own*`, `other*`, `prose*`; `trace2` records session 2; it never overwrites an arm) and logs the processes above 500 MiB beside it; `compare.py [--base=<refs>] <arms>` gives EXP-0011's tables, the verdicts and three other readings, `coverage.py` the coverage of each profile. `research/results/experiments/EXP-0011/run.sh [arm ...]` runs B8 with `-lv 4` and the samplers (arms `ref*`, `pf2*`, `online64*`, `ram2048`, `pin10240`, `ub4096`, `ub4096c` with `UB_CACHE_CUT`, `trace`, `profile`, `combo*` with `COMBO_ENV` and `COMBO_ARGS`; it never overwrites an arm) and `compare.py --base=<refs> <arms>` compares them. `research/results/experiments/EXP-0010/run.sh [arm ...]` runs B8 (arms `rep*`, `lv4`, `lv4b`, `words`; it never overwrites an arm), `summarize.py` compares arms and `batches.py` gives batch times and uploads per request. `research/results/experiments/EXP-0009/gate.sh` runs B1 on the
four prompts with selection traces and checks every group against its policy
(`decompose.py`), then B3 and the tests; `EXP-0009/bench.sh` is the decode A/B
of two policies (B2 and 1024-token runs). `research/results/experiments/EXP-0008/runs.sh` is the light
timeline harness (env.sh, eviction, Nsight, no balloon) with `analyze.py`;
`gate.sh` runs B1 with the ClassLRU arm, B3 and the tests; `policy4.sh` the
four-prompt policy comparison. `research/results/experiments/EXP-0007/runs.sh`
is the full timeline harness (clears the cache variables, balloon at two levels, eviction,
watchdog, typeperf, Nsight, selection trace and copy log; captures in
`C:/nsys/exp0007`), `attrib.py` the fault attribution and `analyze.py` the
pre-registered analysis. Run the correctness gate with
`PIN_PROFILE=C:/nsys/exp0005/profile_bcd.csv` to include profile pinning and
the profile-prefetch rows.
