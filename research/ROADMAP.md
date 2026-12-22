# ROADMAP

Prioritized optimization opportunities. Reordered after every experiment, not
followed blindly. Each item carries an estimate of gain, complexity, risk and
cost, and names the evidence that motivates it.

Last reprioritized: 2026-12-20, after EXP-0013: the Codey track comes first,
in the order Q31, R30 (Q28), R26, R27 (R32 is live in Codey since
2026-12-21). Priorities 1 to 4 keep their order of 2026-11-01 behind it.

**What EXP-0013 changed.** R32 is built and holds: with
`LLAMA_MOE_PIN_COUNTS=<file>` the server counts the experts its small batches
select, saves the counts while it runs (Codey kills its server, so nothing
is written at exit) and pins by them at the next load. On another session's
counts B8 generates 4.7% faster per token, as with a recorded trace (4.4%),
at no cost that shows; the counts are exact and survive a hard kill (Finding
21). The manual step of R31 is gone. Codey has run the new build with the
variable since 2026-12-21. One launch of the deploy binary was a
little faster than every reference of the new build, which one launch cannot
settle (Q31). At night four references were 1.1% apart, a quarter of the
day's spread: effects under 3% should be measured then.

**What EXP-0012 changed.** R31 holds: a pin profile recorded on another
coding session makes B8 generate 4.4 to 4.8% faster per token, 0.7 to 0.9 of
what the session's own profile gives (5.6 to 5.9%), and a profile of prose
1.8 to 1.9%. Reads do not change, no GPU memory is taken, and no launch was
slower than the default. It is the first gain on B8 above the day's spread
that the card can carry, about 2% of a session. The coverage of a profile,
computed from traces, ranks profiles before any launch (Finding 20). What is
left is a profile of real work, which needs the user, and R32, which removes
the manual step. By day the references were 4.9% apart with no window
drawing, so B8 by day needs four references or more.

**What EXP-0011 changed.** R25 is closed with nothing adopted for speed. No
setting of Codey's server beats its present one by more than the day's
spread, except `-ub 4096`, and that one needs 575 MiB of a card that has 0.3
GiB free: it reads long prompts 23 to 29% faster with the display still and
took 73% longer when a window repainted. Paid for out of the expert cache it
is a wash (512 MiB of cache is 6 to 7% of generation). Of the decode wins of
EXP-0005 to 0007 one carries over: the experts pinned by a profile of the
session's own trace, 6.1% of generation in one launch (R31). The probed
prefetch does nothing on a server, online pinning gives 1 to 4%, a larger
pin cap makes it 5% slower (Findings 18 and 19). So the card's memory is the
first lever (Q28: other programs have 2.4 GiB committed on it), then the
profile, the tokens read again (R26) and the bytes of a batch (R27), which
`-ub 4096` bounds from above: 40% fewer bytes over the long reads. B8 by day
needs its references beside it.

**What EXP-0010 changed.** B8, an agent session on the server Codey runs, is
the first measurement in Codey's shape. Reading is 46.5 to 46.8% of the
session and generation the rest, at 23.3 tok/s and a 61.89% hit rate. The
reading is not a cache problem: a batch above 32 tokens uploads 7.0 GiB of
experts at 81 tokens and 14.4 GiB at 2,048, the cache holds 3 GiB, and the
time follows the bytes (Finding 16). Half of the reading is appends of one
batch at 1.96 s and 12.0 GiB each, a quarter is prompts read again after a
cut move or a changed system text (Finding 17), and the server's prompt cache
grows by a GiB for each of those while the machine runs at half a GiB of RAM
available. The earlier belief that reads had become 1.8 times faster since
November came from a benchmark prompt of 20 words (FAILED_APPROACHES.md).
None of the opt-in wins of EXP-0005 to 0007 has run in this shape.

**What the review of Codey's use changed (2026-12-15, before EXP-0010).** The
fork has one user, Codey, and every experiment so far measured a shape Codey
does not run: single-token decode at a 2048 MiB cache in a fresh process, with
variables set that Codey's server never gets. Codey runs one `llama-server`
for many requests at a 3072 MiB cache with `-ub 2048`, and in its live runs
reading the prompt took half the time or more (level 3, Codey's sweeps; none
on the current build). A read above 32 tokens bypasses the cache and uploads
the experts each ubatch uses (Finding 5), so none of the policy, pinning-order
or prefetch results says anything about it yet. `--cache-reuse` is off for
this model (IMROPE), so a prompt that differs early restarts from a context
checkpoint or from zero. And the opt-in wins (profile pinning -31% warm, the
probed prefetch -6%) are off in production, because Codey's server entry
passes arguments only. EXP-0010.md lists the evidence with its levels.

**What EXP-0007 changed.** R12 works, in its probed form. One
`PrefetchVirtualMemory` call per layer over the missed experts' pages that are
not in the working set (`LLAMA_MOE_PREFETCH=2`) takes the profile-pinned warm
token from 41.77 to 39.18 ms (-6.2%; -9.7% over tokens 3-1022) and address
order from 45.16 to 43.42 (-3.9%). Prefetching every missed range (mode 1)
costs more than it saves once pages are resident. The fault attribution
(Q18) changed the picture of what is left: 99.9% of the remaining hard faults are a
pageable expert's first read since the load, and an expert once read
essentially never faults again (Finding 13). Whether a first read faults depends on the expert's
place in the file: the file's last 2.1 GiB never stayed resident after the
load, and the head is lost in file order as the run grows. So the fault cost is
a first-touch cost on pages the RAM budget did not keep, now paid in one
blocking parallel read per layer (0.87 ms per token warm, 3.1 ms over tokens
3-130). Two new items follow: read those experts off the decode thread (R20),
and give the experts more of the budget by releasing the pages of the tensors
uploaded to the GPU at load, which stay mapped after it (R21). A profile-pinned token is now 12.9 compute + 20.1 DMA + 6.1 idle, of which 2.1 ms is the per-layer sync (R14) and 1.6 no-API
idle, 0.87 of it the prefetch calls. 1 GiB less
launch headroom cost 0.5-0.6 s of prefill and 0.93 ms per token warm (R16b, one
level).

**What EXP-0006 changed.** The online profile (R17) works as designed but is not
a free substitute for a file profile. Warm it is within 1 ms of a file profile
from the same kind of text, and it costs about 3 s per 1024-token run up front
at the default cap (6-7 s at 15000 MiB): the passes before the registration are
pageable, and registering takes 0.54-0.57 s. Where the profile does not match
the text it is 6.2% faster warm (one out-of-domain prompt). The larger finding
is about what is left after pinning: every remaining hard fault is a pageable
copy, and under profile pinning 2.0 to 12% of the pageable expert copies fault,
against 0.9% under address order (level 4: the pageable remainder is the cold
tail, whose pages leave RAM between uses; Q18). Slow-copy idle stays at 1.6 to
3.8 ms per token warm under profile pinning (2.6 under address order), which
raises R12. Load-time registration is followed by 0.9 to 2.9 s of GPU idle
before the prompt (R19). With the launch headroom held fixed and a warm-up run,
warm reps of one arm agree within 0.32 ms and no run-position drift is
detectable (R16, its reproducibility half); a drift half EXP-0005's size is not
excluded, and the same arms ran 0.7 to 1.4 ms slower than in EXP-0005, so
compare across sessions only with care.

**What EXP-0005 changed.** Pinning near the Windows budget, the experts a
selection profile uses most first, took the warm 2048 MiB token from 52.95 to
36.43 ms (-31%): 12.9 compute + 18.2 DMA + 5.2 idle. Address order at the same
MiB was 7.3% slower (39.35 against 36.65 ms, matched window 387-841; profile
order is 6.8% faster). On this host the memory lever is now mostly spent, so the
remaining time is the DMA itself and the host's per-layer waits. Overlap (R13)
and the round trip (R14) are what is left. R17 makes the profile gain usable
without a trace file. R10's fixed launch state did not make runs agree, and the
r1 - r2 gaps track both the rise in available RAM (r = 0.79) and the time
between reps (r = 0.91), which this design cannot separate; holding RAM fixed
(R16) has to come with the next timing experiment.

**What EXP-0004 changed.** The policy work (R1 to R6) cut uploaded bytes on the
premise that compute hides behind the copy. It does not: nothing overlaps, and a
warm 2048 MiB token is 12.8 ms compute + 27.1 DMA + 0.1 read-back + 16.1 host
waits. Bytes still matter, but the rate of each byte and the host's waits are
now the larger levers, and their bounds are computed from measured per-layer
times (KNOWLEDGE_BASE.md Finding 10). The host's
memory comes first, overlap second, policy third.

## Done

### R1 - Re-collect the four traces on `d854d98b` and re-validate the simulator

**EXP-0001, Adopt.** Simulator validated to exact hit and fill counts on all four
traces; every simulated figure reproduces within +0.45 points and no ranking
changed. Raw results committed. This unblocked R2 and R3, and it added the paired
per-trace screening rule that both must now use (BENCHMARKS.md).

### R2 - Close more of the Belady gap below the crossover

**EXP-0002, Adopt.** Candidate 2 (frequency plus position in the sweep), chosen
by the Q2 per-layer analysis rather than guessed. Weighting the sampled victim by
the known cyclic distance to its layer's next visit gains **+1.74 to +2.94 points**
of hit rate on hardware and a further **2.3 to 3.4%** of PCIe traffic, is
sign-consistent on all four traces at all eight simulated sizes, stays
byte-identical above the crossover, and passed the correctness gate 8 of 8.
KNOWLEDGE_BASE.md Findings 7 and 8.

Candidate 1 (per-layer slot budgets) was **ruled out by measurement**: the
shared pool with a frequency-scored victim already allocates by cacheability
(top8 share vs per-layer hit rate, r = +0.979). Candidate 3 (admission control)
remains unexplored but EXP-0001 lowered its expected value.

### R6 - Raise the sample count below the crossover

**EXP-0003, Adopt.** 16 -> 32 sampled slots: **+0.53 to +0.86 points** of hit
rate on hardware and 0.76 to 1.12% less PCIe traffic, matching the simulated
prediction within 0.18 points, byte-identical above the crossover, correctness
8 of 8. One constant.

The screen also mapped the whole curve: marginal gain per doubling is +1.40
(8->16), +0.62 (16->32), +0.21 (32->64), -0.04 (64->96), so it saturates near 48
to 64. **32 deliberately leaves +0.21 on the table** for half the sampling work,
per `AGENTS.md`'s preference for the simpler change. Revisiting it is a
one-constant change. KNOWLEDGE_BASE.md Finding 7.

### Q6 - Measure whether the upload overlaps compute

**EXP-0004, Adopt (measurement).** It does not: 0 ns of overlap in every token of
15 traced runs, by construction of the code. The decomposition, the page-fault
mechanism and the bounds below all come from it. KNOWLEDGE_BASE.md Findings 4, 9
and 10.

### R11 - Pin up to the budget, most-selected experts first

**EXP-0005, Adopt** (opt-in `LLAMA_MOE_PIN_PROFILE`, plus the upload split at
pinned-range edges that expert-level pinning requires). Warm, tokens 387-1022:
off 52.95 ms, address order 15000 MiB 39.35 (matched window 387-841), profile
order 14924 MiB **36.43**. Profile against address order is -2.69 ms (-6.8%) at
15000 MiB and -3.55 ms (-8.1%) at the default cap, the same sign in both rounds.
The offline coverage model replays the pageable share to 0.1 points over its
traces' window. The budget is about 15 GiB, and at that size the desktop ran
nearly out of memory in address order (median 243 and 814 MiB available, warm);
the watchdog stopped one rep at 205 MiB. KNOWLEDGE_BASE.md Finding 11.

### R5 - `--load-mode none` against capped in-place pinning

**Settled as an arm of EXP-0005.** It does not pin the full 18.3 GiB. The CUDA
host buffer type caps buffers at 4 GiB, and a chunk that `cudaMallocHost`
refuses silently falls back to pageable memory, so it ran about 80% pinned. Warm
38.21 ms on the matched window: 1.14 ms faster than address order at 15000 MiB,
1.56 ms slower than profile order, and a 15 s load instead of 6.3 to 7.5 s.

### R10 - A controlled baseline (done in part)

**EXP-0005, falsified in part.** Evicting the model by memory pressure before
every run made the launch state reproducibly cold (0 to 7 of 256 probed pages
cached), but reps still differed by up to 3.9% warm and 28% in tokens 3-130, and
r1 was slower than r2 in every arm. The page cache refills from the load's
whole-file prefetch, and how far it gets depends, by hypothesis (confounded
with run order), on available RAM, which rose 1.5 GiB through the session. The
persistent-process run and the B2 reconciliation were not done. They move to
OPEN_QUESTIONS.md Q12, the headroom control to R16.

### R17 - An online selection profile

**EXP-0006, Adopt** (opt-in `LLAMA_MOE_PIN_ONLINE=<N>`). Warm (tokens 387-1022)
within 1 ms of the file profile at both caps: on64 +0.65, on128 -0.16, on64x15k
+0.83, on128x15k +0.90 ms, slower in both rounds in three of four arms, with a
deficit after the registration that fades by about token 640 (split post hoc;
consistent with first touches, not shown directly). Over tokens 3-1022 it beats
address order by about 1% (-0.47, -0.54 ms) and, at the default cap, trails the
file profile by about 3.5 ms per token (2.7-3.2 s per 1024-token run end to
end), mostly the pageable passes before the registration; at 15000 MiB by 7.05
to 7.6 ms per token (6-7 s). On one out-of-domain prompt it is 6.2% faster than
the file profile warm and 0.64 s ahead end to end. The register calls take
0.54-0.59 s at the default cap; at 15000 MiB one token stalls for 1.4-1.8 s.
KNOWLEDGE_BASE.md Finding 12.

### R16 - Hold RAM headroom fixed (done in part)

**EXP-0006, the reproducibility half holds.** With a balloon holding 19968 MiB
available at every launch, a discarded warm-up run and a new arm set in ABBA
order, reps
agree within 0.8% warm and the slope of r1 - r2 against the rep gap is +0.011
ms per position (95% CI -0.036 to +0.058; EXP-0005: 0.13). Several things
changed at once, so the result is not attributed to the headroom alone. The
prefill clause needs two or more levels: R16b.

### R12 - Fault in each layer's missed experts with one batched prefetch

**EXP-0007, Adopt** (opt-in `LLAMA_MOE_PREFETCH=2`, probed; mode 1 prefetches
every missed range). Gate G: one `PrefetchVirtualMemory` call over cold expert
ranges plus the copies took 0.24 to 0.32 of the faulting copies' time, and
cost 0.12 to 0.26 us per 4 KiB page already in RAM. Warm, mode 2 against no
prefetch: -2.59 ms (-6.2%) under the profile, -1.74 (-3.9%) under address
order; mode 1 -0.96 and +2.03. Cold unpinned (tokens 3-126), mode 1 -12.91 ms
(-16.5%). Same sign in both rounds everywhere; outputs unchanged. Mode 2 was
not run unpinned or at 15000 MiB (R12b). KNOWLEDGE_BASE.md Finding 13.

## Codey track

Judged on B8 (BENCHMARKS.md), against references run beside the arms
(EXP-0011: by day one reference is not enough).

### R24 - Measure an agent session on Codey's server configuration (B8)

| | |
|---|---|
| Motivated by | The review above: no benchmark here had Codey's shape, and Q8 and Q12 were open for the same reason. |
| Hypothesis | H1 to H8 in EXP-0010.md. |
| Status | **Done in EXP-0010: Adopt** (measurement, no code change). H4 failed for one of two cut moves. Not done: one real Codey session with `-lv 4` (needs the user). |

### R25 - What needs no new code, each as an arm of B8

| | |
|---|---|
| Motivated by | EXP-0010: the opt-in wins were measured in decode at a 2048 MiB cache (the probed prefetch -6.2% warm, profile order -8.1% against address order at the default cap, EXP-0005 and 0007) and never on a server; variables in the user environment reach Codey's server as `GGML_CUDA_REGISTER_HOST` does; the prompt cache takes 3.8 GiB in one session on a machine with 0.5 GiB available; a long read is one 14.4 GiB upload per 2,048 tokens. |
| Hypothesis | (a) `LLAMA_MOE_PREFETCH=2`, and `LLAMA_MOE_PIN_ONLINE=64` or a profile from a B8 trace, each cut B8's generation time by 3% or more and slow no read. (b) `--cache-ram 2048` keeps both restores (the parent after the sub-agent and after the topic request) and raises the median available RAM by 1.5 GiB or more. (c) `-b 4096 -ub 4096` fits the card and cuts the read time of pages, cut moves and system changes by 15% or more. (d) With (b), a larger `LLAMA_MOE_PIN_MIB` cuts the read time (a pinned byte moves at 12.8 GB/s, a pageable one at 8.2 to 8.9). |
| Falsifiable by | Each arm against `rep1` and `rep2`, whose totals repeat within 1.6% (reads) and 0.4% (generation): a gain under the stated size, a slower read, a lost restore, or a launch that does not fit. Tokens read and reused must stay equal except in (b). |
| Expected gain | Generation 5 to 10% (level 4: decode results at another cache size and pinning). Long reads up to 40 s of B8's 212 s of reading at half the batches (level 4, an upper bound: the upload share of a batch is from two points). |
| Complexity | None for the arms. Adopted ones become Codey's arguments or user environment, then arguments in place of variables. |
| Risk | RAM for (d), VRAM for (c): the card peaked at 7.5 to 7.6 of 8.19 GiB. B3 has no row at `-ub 4096`. |
| Cost | Low: 8.5 minutes an arm. |
| Status | **Done in EXP-0011: Reject** as a source of speed. (a) fails for the prefetch (-1.5%, noise) and holds for online pinning in one launch of three (1 to 4% of generation, 5 to 13 s more on the first read); a file profile of the session's own trace gives -6.1% in one quiet launch of two (R31). (b) keeps both restores and frees 1.8 GiB of private memory, but the available RAM does not rise and no time changes: `--cache-ram 2048` was proposed for Codey for memory only, and is in its arguments since 2026-12-21. (c) reads long prompts 23 to 29% faster and does not fit: 0 MiB free, a collapse when the desktop drew; with the cache cut by 512 MiB the sum is -0.9%. (d) is reversed: reads +5.0%, generation +4.8%. |

### R30 - Give the server more of the card (Q28)

| | |
|---|---|
| Motivated by | EXP-0011, Finding 18: 0.3 GiB of the card is free in Codey's configuration, other programs have 2,381 MiB committed on it (1,540 the `dwm` of the Remote Desktop session), and a repainting window costs a request 6 to 30% of its reading. 512 MiB is worth 6 to 7% of generation as cache or 10 to 14% of reading as `-ub 4096`. |
| Hypothesis | Not fixed yet: it depends on what can move. With 600 MiB or more taken back, `-ub 4096` at the full cache holds its 6.6% with the desktop drawing; with 1.1 GiB, a cache of 3,584 MiB on top. |
| Candidates | Remote Desktop sessions composed without the hardware adapter; `codey-gui.exe` on the processor's Radeon by its Windows graphics preference; the display on the board's output. All are the user's settings, none is a change to the fork. |
| Falsifiable by | The server's query at exit (free MiB), the committed counters by process, and B8 with a window drawing through a whole launch. |
| Risk | The desktop gets slower. Nothing here was tried. |
| Cost | Low for the fork; it needs the user at the machine. |

### R31 - Pin by a profile of a coding session (Q29)

| | |
|---|---|
| Motivated by | EXP-0011, Finding 19: `LLAMA_MOE_PIN_PROFILE` with B8's own trace generates 6.1% faster per token (one quiet launch; reads unchanged, nothing lost at the start), where online pinning gets 1 to 4% and costs the first read. The profile was of the session it ran on. |
| Hypothesis | A profile from a second session (`agent_session.py --seed 2`) keeps at least half of that on B8: generation 3% or more below references run beside it, in two launches, reads not more than 2% above. |
| Falsifiable by | Two launches each of the own profile, the other session's profile and the reference, interleaved, on matched quiet requests. |
| Expected gain | Up to 6% of generation, about 3% of a session (level 1 in sample, one launch). |
| Complexity | None in the fork. For Codey: one variable in the server's environment and a profile file, then a profile of its real traffic (a trace of one session, which needs the user). |
| Risk | Low. The profile is read at the load; B3 covers profile pinning. |
| Cost | Low: a runner that takes a second session, 7 launches. |
| Status | **Done in EXP-0012: Adopt** (measurement). Generation -4.4% per token with the other session's profile (-4.8% with a third launch; -1.4 to -7.6% by launch), -5.6% (-5.9%) with B8's own, -1.8% (-1.9%) with prose; reads +1.0%, +0.6%, -5.0%. Left: a trace of one real Codey session as the profile, and the variable in the server's environment; both need the user. |

### R32 - The server keeps its own pin profile

| | |
|---|---|
| Motivated by | EXP-0012, Finding 20: a profile of an earlier coding session gives 0.7 to 0.9 of the gain of the session's own, and Codey's server takes arguments and one inherited variable only. A trace file is 10 to 14 MB per session and has to be made by hand. |
| Hypothesis | With the counts of small-batch selections written at exit and read at the next load, a second launch of B8 generates 3% or more faster per token than the default pinning and within 1.5 points of `LLAMA_MOE_PIN_PROFILE` with B8's trace, reads not more than 2% above. |
| Falsifiable by | B8 twice on one profile file against `own*` and `ref*` of `EXP-0012/run.sh`, four references. |
| Expected gain | 4 to 6% of generation, about 2% of a session (level 1 for a file profile). |
| Complexity | Low to moderate: online pinning already counts selections; add a file of 10,240 counts beside the model or at a path from an argument, written at exit and merged with decay at the load. A server argument, since Codey passes arguments only. |
| Risk | A profile of one kind of work pinned for another: prose's profile still did not lose to the default in three launches. A stale file after the model changes: key it by the model's size and expert shape. |
| Cost | Moderate: a patch to `src/llama-moe-cache.cpp` and the argument parser, B3 for the new path, 8 launches. |
| Status | **Done in EXP-0013: Adopt** (the patch). As built: a variable, `LLAMA_MOE_PIN_COUNTS`, not an argument; saved every 1,024 small batches and at teardown, not only at exit, because Codey stops its server with a hard kill; no decay; the file is checked by each layer's expert count and bytes. Generation -4.7% per token with the counts of session 2 (-4.2, -4.9, -4.9), -4.4% with session 2's trace as the profile, reads -0.3%. The comparison with B8's own trace named above was not run: the experiment fixed the comparison with the same session's trace instead (0.2 points apart). Live in Codey since 2026-12-21. Left: Q31, and a decay if Codey's work turns out to shift (not justified yet). |

### R26 - Stop reading the same tokens again

| | |
|---|---|
| Motivated by | EXP-0010, Finding 17: a changed end of the system text reads 14,038 tokens again (20 to 21 s, once per user turn that follows edits in Codey); a cut move reads the kept half again (13 to 19 s); the thinning of checkpoints costs about 2,000 tokens (2.4 s) more at each cut move and sub-agent start. |
| Hypothesis | (a) In Codey, the tool history placed after the conversation instead of at the end of the system text makes `system_changed` an append (under 2.5 s). (b) In the server, never thinning the checkpoint at the start of the first user message saves about 2,000 tokens at each cut move and sub-agent start. (c) In Codey, a cut that keeps a quarter of the budget instead of half reads a third as many tokens again per appended token (level 4: arithmetic), at the price of history. |
| Falsifiable by | B8 with the session changed for (a) and (c) (`agent_session.py` has both shapes in one place), and the server patched for (b): tokens reused, which are exact. |
| Expected gain | (a) 18 s of B8's 212 s of reading, and in use a 20 s wait at the start of a turn. (b) about 7 s. (c) up to 20 s. |
| Complexity | (a) and (c) are Codey changes. (b) is a few lines in `tools/server/server-context.cpp`, an upstream file: a merge cost. |
| Risk | (a) and (c) change what the model sees: Codey's own evals decide. |
| Cost | Low for the measurement. |

### R27 - The bytes of a read batch

| | |
|---|---|
| Motivated by | EXP-0010, Finding 16: an append of one batch is 1.96 s and 12.0 GiB, and such appends are half of the reading. The cache cannot help (16% of the experts held, 58 to 92% needed). |
| Hypothesis | Not fixed yet: Q24 first. A timeline of a 300-token and a 2,048-token read says how much of a batch is DMA, staging, faults and compute, and whether they overlap. |
| Bound | EXP-0011: `-ub 4096` uploads each layer's experts once for 4,096 tokens instead of twice: 40% fewer bytes and 23 to 29% less time over the long reads. That is what any way of not uploading an expert twice within one read can reach, and its price there was 575 MiB of compute buffer. The 54 appends of one batch (half of the reading) are not touched by it. |
| Candidates | The next layer's experts uploaded while the current layer computes; the CPU for an expert that one or two tokens of the batch use; two ubatches of a long read taken through each MoE layer together, without the larger buffer for the rest of the graph. A larger pinned share is out (EXP-0011: +5% with 2.3 GiB more pinned). Each needs its bound from the timeline before any code. |
| Cost | Low for the timeline (B7's method on two requests). |

### Behind these

- **R28 - The cold start.** The first read after a load took 17.5 to 35.5 s
  for 12,336 tokens (EXP-0010). R19, R21 and a warm-up request after the load.
- **R29 - Generation in Codey's shape.** 61.89% hits at 3072 MiB and 227 MiB
  uploaded per generated token (Q27 first: the trace of B8 traffic from
  EXP-0011, replayed against its two measured points, 57.56% at 2,560 MiB and
  61.84% at 3,072). Then R20 and R13, measured on B8.
- **Codey's speed check** should read source text and report uploaded bytes
  (the server would need them in `timings`: a small part of R25's flags).
- R23, R2b and R3 move behind all of these: a few tenths of a point of hit
  rate in a band of cache sizes Codey does not use.

## Priority 1

### R22 - ClassLRU above one token's experts, the sampled SLRU victim below

| | |
|---|---|
| Motivated by | EXP-0008: on four prompts, upstream's ClassLRU (run on the host, exact against its tuning-script port) beats the shipping SLRU from 586 MiB up by +0.2 to +5.0 points (2048 MiB: +0.38 to +2.16 points, 1.0 to 5.6% fewer misses) and loses at 256 and 384 MiB by 0.7 to 2.8; 528 MiB is mixed. The turn is at the SLRU's own crossover (about 1.0 slots per token's experts). |
| Hypothesis | Planning with ClassLRU when a group has at least one token's experts in slots, and with the SLRU's sampled victim below, beats the shipping policy at every size on all four traces (ties below the crossover by construction). |
| Falsifiable by | Any size where the hybrid loses on a trace in B1, or a B2 loss above 1% at 2048 MiB (ClassLRU's victim scans up to 8 class lists). |
| Expected gain | B1: the ClassLRU column above the crossover. Decode: about 5% fewer uploaded bytes at 2048 MiB is about 1 ms per token of DMA at EXP-0008's 22 ms. |
| Complexity | Small: the switch exists (`use_classlru` per group), it needs a per-group rule instead of the variable; B1, B3, the simulator's policy list. |
| Risk | Low for correctness (the arm passes B3); it narrows the fork's policy claim to the sampled victim below one token's experts. Needs the user's decision: the default stayed SLRU at the `10c477876` merge. |
| Cost | Low: about 21 B1 runs and one B2. |
| Status | **Done in EXP-0009: Adopt, the default.** B1 ties at 256 to 586 MiB and wins on all four traces at 645 to 2048 MiB; B2 +5.7% at 2048 MiB; -5.0% per token at 1024 MiB. As worded the hypothesis fails at 610 MiB (outside B1's sweep): -0.84 points on `prompt_c`, +0.08 to +2.34 on the others. |

### R23 - Map the switch between ClassLRU and the SLRU near one token's experts

| | |
|---|---|
| Motivated by | EXP-0009: the hybrid switches at exactly one token's experts per group. Replayed offline group by group at 586 MiB, ClassLRU gains +0.40 to +0.74 points in the 36-layer group (0.99 tokens' worth, against the sampled SLRU) and loses 0.04 to 0.18 in the 3-layer group (0.92); on hardware it lost on one trace at 1.035 (610 MiB, against the SLRU without sampling) and won on all four at 1.09 (645 MiB). |
| Hypothesis | A switch at about 0.95 tokens' worth gains +0.40 to +0.74 points at 586 MiB without a loss at the B1 sizes; just above one token neither policy wins on all traces. |
| Falsifiable by | Any switch point that loses on a trace at a size where the current rule does not, in B1 at about 10 sizes from 0.85 to 1.2 tokens' worth. |
| Expected gain | Small: up to about +0.7 points in a narrow band of sizes (about 560 to 625 MiB on this model: the 36-layer group from 274 to 287 slots, the 3-layer group at 23). |
| Complexity | Low with an exact offline SLRU: port the LCG into `moe_sim.py`'s sampled SLRU (it uses Python's RNG now), check it against EXP-0009's hardware traces, then sweep offline; the rule is one comparison. |
| Risk | Overfitting four prompts of one model: hold one trace out. |
| Cost | Low: offline after the port, then one B1 check on hardware. |

### R12b - Probed prefetch where it has not run, then the default

| | |
|---|---|
| Motivated by | EXP-0007: mode 2 won warm in both pinning orders and both rounds, but ran only pinned at the default cap on one prompt; the cold unpinned arms ran mode 1 only (-16.5%). EXP-0011: on Codey's server (3,072 MiB cache, the default pinning) mode 2 changes nothing (+0.2% and -1.5% of generation), so the default would not help Codey; what is left for it there is the cold start (R28). |
| Hypothesis | Mode 2 is no slower than mode 1 cold and unpinned, and no slower than no prefetch anywhere (pageable warm, 15000 MiB, the story prompt), so it can be on by default whenever the cache is. |
| Falsifiable by | Any arm where mode 2 is slower than no prefetch by more than 0.3 ms per token warm in both rounds, or slower than mode 1 cold. |
| Expected gain | None new warm; it decides the default. Cold, unpinned, about mode 1's -12.9 ms per token over tokens 3-126 (pageable warm was not run: unknown, bounded by its slow-copy idle, 6.7 ms in EXP-0004). |
| Complexity | None (arms only), plus the default switch. |
| Risk | Low; B3 already covers mode 2 around pinned experts. Add a pageable mode-2 row. |
| Cost | Low: EXP-0007's harness, about 10 runs. |

### R20 - Read the never-read pageable experts ahead of need, off the decode thread

| | |
|---|---|
| Motivated by | EXP-0007 (Finding 13): 99.9% of the remaining faults are first reads since the load, and an expert once read essentially stays; mode 2 still blocks 0.87 ms per token warm and 3.1 ms over tokens 3-130 in its prefetch calls, reading only such experts |
| Hypothesis | A background thread that, after the prefill, reads the pageable experts the decode has not yet read (into the working set, most selected first by the profile, in the lost regions first: the file's tail and the head behind the front) removes most of that blocking time without slowing the decode. |
| Falsifiable by | No-API idle not falling by at least half against mode 2, or the decode slower in tokens 3-130 (disk contention with the decode's own reads), or the lowest available RAM below the 300 MiB floor. |
| Expected gain | At most about 0.9 ms per token warm and 3 ms over tokens 3-130 under the profile (the no-API idle mode 2 adds); about 1.4 s per 1024-token run. |
| Complexity | Small to medium: a thread, the pageable ranges (the pinned table already gives them), a touch or a prefetch plus touch, stopping at teardown. |
| Risk | Medium: the budget is the limit. The 18.3 GiB of experts and the process do not fit in what is available here, so reading the lost experts back takes pages from somewhere (the front would move faster, or other processes page out). Settle Q21 first; R21 may be the better first step. |
| Cost | Low to measure with EXP-0007's harness and copy log. |

### R21 - Release the mapped pages of the tensors uploaded to the GPU

| | |
|---|---|
| Motivated by | EXP-0007 (Finding 13): the file's last 2.1 GiB never stays resident after the load at about 19.5 GiB available, and those experts' first reads fault 82 to 100% of the time (23 to 54% of all slow first reads over tokens 3-1022). The non-expert tensors uploaded to the GPU (2.0 GiB of the 2.49 GiB; the 0.5 GiB token embedding stays in a CPU mapping) are read through the mapping and stay mapped: the loader unmaps only the file before the first and after the last CPU-mapped tensor (here about 0.5 GiB), and on Windows `llama_mmap::unmap_fragment` does nothing (level 2, code) |
| Hypothesis | After the load those pages sit in the working set (level 4), where nothing trims them; releasing them (unmapping and remapping only the CPU-side ranges, or removing them from the working set) gives about 2.0 GiB back to the experts, so the tail stays resident and the head front moves later. |
| Falsifiable by | `QueryWorkingSetEx` after the load showing the non-expert pages not in the working set (then there is nothing to release), or slow first reads per token not falling by at least a third with them released. |
| Expected gain | Bounded by the faults' cost: 3.5 ms per token of slow-copy idle warm under the profile without a prefetch, 0.87 ms of blocking reads with mode 2. The tail alone is 28% of the slow first reads over tokens 3-1022 but only about 10% warm (its experts are first read early); the freed RAM should also hold back the head's front, which is most of the rest. Also the prefill (H4: headroom costs it), and 2.0 GiB of RAM for every user who offloads a model like this one with mmap (on Linux the kernel can reclaim clean mapped pages, so the gain there is untested), which is upstream material. |
| Complexity | Small to measure (one query after the load); medium to fix (Windows has no partial unmap of a view: remap the expert ranges as separate views, or use the working-set trim calls on the ranges). |
| Risk | Low to measure; medium to fix (the CPU-side tensors, such as the token embedding, must stay mapped). |
| Cost | Low. |

### R14 - Shorten the per-layer host round trip

| | |
|---|---|
| Motivated by | EXP-0004: sync, 32-byte read-back, plan, the pageable slot-map copy and the graph launch cost 65 to 86 us per layer, 2.6 to 3.4 ms per token; the slot map is never registered |
| Hypothesis | Registering the slot-map buffer and dropping one of the two syncs per layer saves at least 1.5 ms per token. |
| Falsifiable by | Less than 1 ms per token of change on the timeline. |
| Expected gain | At most 2.6 to 3.4 ms (5% pageable, 7 to 9% of EXP-0005's 36.4 ms pinned token; its sync idle alone is 2.3 ms). |
| Complexity | Small for the registration; dropping the scheduler's sync touches `ggml-backend.cpp`, which is shared by every backend. |
| Risk | Medium: the sync orders the slot-map write against earlier reads. Needs B3. |
| Cost | Low. |
| Status | **Half tested in EXP-0008, falsified for that half.** The slot maps in pinned memory removed the map's 28 us wait, but the GPU then waited as long for the host's graph launch: warm +1.0 to +2.5 ms per token (both reps), B2 +1.1% inside its spread. Removed. The host calls each graph launch a median 57 us before the GPU reaches it with pageable maps and 33 to 38 us with pinned ones, and its time inside `cudaMemcpyAsync` grew by 1 to 2 ms per token (not isolated). The other half (one sync less) is bounded by the same traces at 0.4 to 0.8 ms per token. Check the host's lead before predicting a gain from a removed GPU-side wait. |

## Priority 2

### R13 - A copy stream with next-layer prediction

| | |
|---|---|
| Motivated by | Finding 10: overlap can hide at most 9.4 ms per token pageable (17%) and about 9 of about 35 after full pinning (26%); EXP-0005's profile-pinned token is 36.4 ms, of which 18.2 is DMA serialized with 12.9 of compute. The two closest studies measure 8 to 15% of token time from prefetch alone, the wider literature +5 to +34% tokens per second, about 5 to 25% of token time (SOURCES.md) |
| Hypothesis | Uploading layer `il+1`'s predicted experts on a second stream during split `S(il)` hides at least 4 ms per token warm. |
| Falsifiable by | Gate 1: a microbenchmark where a pinned host-to-device copy on a second stream does not run concurrently with a kernel under WDDM with one copy engine. Gate 2: next-layer recall below about 70% (Q7 offline from the traces for selection-based predictors; the router-on-current-hidden-state predictor needs a hidden-state dump). |
| Expected gain | 4 to 7 ms per token, bounded at 9.4. |
| Complexity | **Large**: a second stream and events, ordering each fill after the last kernel that read the evicted slot (the pool is shared by a whole cache group), and the CUDA graphs. |
| Risk | Medium to high: correctness of slot reuse, and upstream acceptance of a scheduling change. |
| Cost | High. Run both gates first; they are cheap. |

### R18 - A hybrid profile: the file profile at load, re-ranked online

| | |
|---|---|
| Motivated by | EXP-0006: the online profile matches a same-domain file profile warm but pays about 3 s up front at the default cap (6-7 s at 15000 MiB); on an out-of-domain prompt the file profile kept only a 1.5% warm gain over address order and the online profile was 6.2% faster than it |
| Hypothesis | Pinning the file profile at load and, after N passes, swapping its least selected experts for the run's own most selected ones keeps the file profile's start and reaches the online profile's warm speed out of domain. |
| Falsifiable by | Warm out of domain more than 1 ms slower than the online profile, or in domain more than 1 ms slower than the file profile, or a whole-run cost above 1 s against the better of the two. |
| Expected gain | Out of domain about 2 ms per token warm without the online profile's pageable start; in domain none. |
| Complexity | Medium: unregistering a range while no copy reads from it (the stream is idle at the registration point), and the range table and edge split updated in place. Registering in chunks across passes would also spread the 15000 MiB stall (R19). |
| Risk | Medium: unregister under WDDM is untested here; the swap must not race uploads. |
| Cost | Low to measure once written; reuses EXP-0006's harness and prompts. |

### R19 - The deferred residency cost of registration

| | |
|---|---|
| Motivated by | EXP-0006: registering 7.66 GiB of evicted pages takes 2-3 ms, but a GPU-idle stream sync of 0.9 to 2.9 s follows every load-time registration before the prompt (at most 53 ms in arms that pin nothing at load); mid-run at 15000 MiB one token stalls 1.4 to 1.8 s, inside one register call (N = 64) or at the next sync (N = 128) |
| Hypothesis | The cost is paging the non-resident registered pages into RAM (level 4; the balloon's pressure is the other candidate), in the register call or at the next submission. Prefetching the range before registering it (as the load's prefetch does) moves the cost off the critical path. |
| Falsifiable by | The idle sync unchanged when the registered pages are resident first (no eviction, or a prefetch before registering). |
| Expected gain | Time to first token: up to 1.2 s at the default cap (1.5 s on the story prompt), 2.9 s at 15000 MiB; the online profile's 15000 MiB stall. |
| Complexity | Small to measure (a microbenchmark with `cudaHostRegister` on an evicted file mapping); the fix is a prefetch call. |
| Risk | Low. |
| Cost | Low. |

### R16b - Prefill against launch headroom (the rest of R16)

R16's reproducibility half is done (EXP-0006). EXP-0007 added one level 1 GiB
lower (18944 MiB): prefill 3.22-3.25 s against 2.59-2.74, slow copies over
tokens 3-1022 5.00 per token against 3.70, +0.93 ms per token warm, all in
both rounds. A slope needs a third level; 2 GiB below 19968 would cross the 300 MiB floor
under both pinnings (`prof-lo`, 1 GiB below, already reached 919 to 1015 MiB
during the decode), so place it above 19968 (for example 20992 MiB) or at
most about half a GiB below 18944, with profile pinning.
Originally: whether prefill time and slow copies rise as the launch headroom
falls needs two or more balloon levels. It may also explain why EXP-0006's arms ran 0.7 to 1.4
ms slower warm than EXP-0005's (mostly slow-copy idle, at 0.2 to 1.7 GiB less
headroom); the page cache is an untested alternative. Fold it into the next
timing experiment as a second balloon level.

## Priority 3

### R2b - Close the rest of the Belady gap

| | |
|---|---|
| Motivated by | Finding 6 after EXP-0002: the policy now closes 58 to 62% of the gap at 256 to 528 MiB, but Belady still gets 32.01% where it gets 18.68% at 256 MiB |
| Hypothesis | None formed yet. The two structural facts available (routing skew, cyclic sweep) are both now exploited, so the next candidate needs a new source of information. |
| Falsifiable by | n/a until a hypothesis exists. |
| Expected gain | 13 points of hit rate remain at 256 MiB, but the easy structure is spent. Each point is worth less than it looked before EXP-0004: warm, DMA is about half a token, so 1% fewer bytes is about 0.5% of token time. |
| Complexity | Unknown. |
| Risk | - |
| Cost | Low to screen, once there is something to screen. |

**Screening rule, from EXP-0001:** compare paired per trace and require the sign
of the delta to agree on all four traces. One policy varies by 4.2 to 7.3 points
between traces, so a positive mean is not evidence.

Candidate status after EXP-0002:

1. **Per-layer slot budgets - ruled out.** The per-layer breakdown showed the
   shared pool already allocates by cacheability (top8 share vs per-layer hit
   rate, r = +0.979) while the gap to Belady is near-uniform across layers
   (stdev 3.23). There is little for an explicit budget to win. KNOWLEDGE_BASE.md
   Finding 8.
2. **Frequency plus position in the sweep - done,** EXP-0002, adopted.
3. **Admission control - still open, expected value lowered.** EXP-0001 showed
   S3-FIFO is a wash with the branch from 528 to 1024 MiB, so the admission idea
   is worth isolating from the FIFO structure but is unlikely to be large.

Two genuinely new sources of information, neither yet tried:

4. **Layer-to-layer prediction** (OPEN_QUESTIONS.md Q7). Pure offline analysis on
   committed traces. Now doubly useful: it is also R13's predictor.
5. **Profile-driven resident hot set**, which is what upstream #30594 is building.
   Prefer the upstream solution.

Not a candidate: **full LFU**. EXP-0001 showed it wins only at 256 MiB, and not
sign-consistently. See FAILED_APPROACHES.md.

### R3 - Measure whether the crossover switch should be a ramp

| | |
|---|---|
| Motivated by | Finding 3: frequency wins below 1.0 slots per token, loses 2 to 3 points above it; the switch is currently a hard step at 1.0 |
| Hypothesis | Between 1.0 and about 1.2 slots per token a blend beats both pure policies, because thrash decays gradually rather than stopping at exactly one token. |
| Falsifiable by | No blend beating `max(frequency, recency)` at any size in 1.0 to 1.3 slots per token, with the sign agreeing on all four traces. |
| Expected gain | Small, 1 to 3 points over a narrow band of cache sizes. |
| Complexity | Low. |
| Risk | Low, but it adds a tuning constant, which upstream dislikes and which the current hard switch deliberately avoids. |
| Cost | Low - the simulator is validated. |

The band is narrow and the gain is small, and the present design's main virtue
with reviewers is that it introduces **no** new constant.

EXP-0001 made this slightly less attractive. At 586 MiB (0.99 slots per token)
the sampled victim already wins by 7.88 points, sign-consistent on all four
traces, and at 645 MiB (1.09) it loses by 1.75. The transition is sharp rather
than gradual, which is what a hard switch handles well. The remaining question is
only whether anything useful sits between 0.99 and 1.09, a band this model's
group arithmetic barely resolves.

### R4 - Separate the pinning gain from page residency

| | |
|---|---|
| Motivated by | Finding 4: on this host the pinning gain is partly avoided page faults. EXP-0004 split it at 42% pinned (cold 78 to 86% faults; warm mostly DMA contention), so what is left is whether pinning pays when nothing faults |
| Hypothesis | With the page cache fully warm and enough free RAM that the mmap working set never misses, pinning still gives a double-digit gain from removing staging contention alone. |
| Falsifiable by | Pinning giving no gain once page residency is controlled for. |
| Expected gain | None new - this is **attribution**, which decides whether the pinning commit is worth proposing upstream at all. EXP-0004's warm window suggests about 6.9 ms of the 9.6 saved is DMA and staging, which favours it (level 4 until a host without faults confirms it). |
| Complexity | Low in code, high in method: this machine has 31.11 GiB against an 18.32 GiB working set. |
| Risk | Low. |
| Cost | Medium. Needs a smaller MoE model whose expert working set fits comfortably in RAM, which is **not currently on disk**. |

Blocked on acquiring a smaller MoE model. Recorded in OPEN_QUESTIONS.md as Q3.

## Priority 4 - not yet justified

### R15 - Staging-contention microbenchmark

EXP-0004 found pageable DMA at 8.2 GB/s while the host stages the next copy and
13 GB/s when it does not. A microbenchmark (pageable and pinned DMA with and
without a concurrent host `memcpy`) would say whether host memory bandwidth or
the driver's staging path is the cause. Bounded at about 8 ms per token at 2048
MiB pageable today, but R11 removes most of it, leaving about 1.5 ms on the
bytes still pageable at the cap. Mainly explanatory. EXP-0005 adds a second
thing to explain: pageable copies ran at 8.5 to 8.9 GB/s in off, the
address-order arms and none, and 10.5 to 11.3 in the profile arms. Their count
does not explain it: prof7842 (22.3% of warm upload bytes pageable) has more
than addr15000 (20.2%) or none (18.5%), which ran at 8.5 to 8.9.

### R9 - Populate the cache from the prefill

Finding 5 shows prompt processing pushes 5.7 GiB with zero reuse. Upstream
#30594 is already attacking this, and the knowledge base records the bypass as
deliberate. **Prefer the upstream solution**; revisit only if #30594 stalls.
Watching it is cheaper than duplicating it.

### R7 - Second MoE architecture

Every policy result rests on one model with 256 experts and 8 used per token.
Finding 2's skew is what makes the frequency policy work, and a model with fewer
experts or flatter routing should show less. This is the single largest
**external validity** gap in the project, but it needs a model that is not on
disk. See OPEN_QUESTIONS.md Q4.

### R8 - Multi-GPU and heterogeneous placement

Listed in the project directive, but this machine has one GPU. Cannot be
investigated here; recorded so it is not mistaken for untried-but-possible.

## Explicitly not on the roadmap

Rejected with evidence; see FAILED_APPROACHES.md before reviving any of these.

- Previous-token expert prefetch (token-to-token overlap is only 31 to 37%).
- Frequency sampling from the LRU end.
- Pure random eviction.
- Full LFU everywhere.
- Timing policy changes with `llama-completion -v`.
- Reading uploaded bytes over token time as a link rate.
- Expert-level pinning without splitting copies at the pinned ranges' edges
  (the driver rejects a copy that starts in a registered range and runs past it).

S3-FIFO is a partial exception: rejected as a whole-cache policy, but its
admission idea survives as R2 candidate 3.
