# EXPERIMENTS

Chronological index. One row per experiment, newest last. Detailed records in
`research/experiments/EXP-XXXX.md`.

Outcome classes: **Adopt** (reproducible improvement, no unacceptable
regression), **Refine** (promising, justifies a focused follow-up), **Reject**
(no benefit or unacceptable trade-off), **Inconclusive** (insufficient evidence,
with the missing test named).

| ID | Date | Hypothesis | Outcome | Measured | Record |
|---|---|---|---|---|---|
| EXP-0000 | 2026-10-24 to 10-25 | Retrospective: the work that predates this research system | Adopt (eviction policy), Inconclusive (pinning) | hit rate +8.7 to +26.5 points below the crossover, PCIe traffic -11 to -27% | [EXP-0000.md](experiments/EXP-0000.md) |
| EXP-0001 | 2026-10-26 | The simulator still matches llama.cpp on `d854d98b`, and the policy rankings are unchanged | **Adopt** (infrastructure; no perf claim) | simulator exact to hit and fill counts on 4/4 traces; every simulated figure within +0.45 points; no ranking changed | [EXP-0001.md](experiments/EXP-0001.md) |
| EXP-0002 | 2026-10-26 | Weighting the sampled victim by the known cyclic distance to its layer's next visit beats use count alone | **Adopt** | hit rate +1.74 to +2.94 points on hardware, PCIe traffic a further -2.3 to -3.4%, sign-consistent on 4/4 traces at 8/8 sizes, byte-identical above the crossover, correctness 8/8 | [EXP-0002.md](experiments/EXP-0002.md) |
| EXP-0003 | 2026-10-26 | Sampling 32 slots instead of 16 is a free gain below the crossover | **Adopt** | hit rate +0.53 to +0.86 points, traffic -0.76 to -1.12%, within 0.18 of the simulated prediction, byte-identical above the crossover, correctness 8/8 on a new base | [EXP-0003.md](experiments/EXP-0003.md) |
| EXP-0004 | 2026-10-31 | The expert uploads overlap compute, so the copy is the bottleneck (Q6) | **Adopt** (measurement; no code change). H1 falsified | overlap 0 ns in every token of 15 traced runs; warm 2048 MiB token 56.2 ms = 12.8 compute + 27.1 DMA + 0.1 read-back + 16.1 idle; cold short pageable runs 55-66% page-fault waits; overlap bound 9.4 ms/token (17%) | [EXP-0004.md](experiments/EXP-0004.md) |
| EXP-0005 | 2026-10-31 | Pinning about 15000 MiB, most-selected experts first, cuts the warm 2048 MiB token to 42 ms or less, and beats address order at the same MiB (R11); a fixed page-cache state makes reps agree within 3% (R10); `--load-mode none` (R5) | **Adopt** (opt-in `LLAMA_MOE_PIN_PROFILE`, upload split at pinned-range edges). R10 falsified in part | warm 52.95 -> 36.43 ms (-31%) at 14924 MiB by profile; profile vs address -2.69 ms (-6.8%) at 15000 MiB, -3.55 ms (-8.1%) at the default cap, same sign both rounds; `--load-mode none` about 80% pinned, 38.21 ms (matched window); correctness 10/10 at 256 tokens with every expert on the GPU, and the old gate found to compare CPU with GPU | [EXP-0005.md](experiments/EXP-0005.md) |
| EXP-0006 | 2026-10-31 | Pinning by the run's own first 64 or 128 decode passes is within 1 ms of the file profile warm and beats address order over the whole run (R17); the file profile transfers worse to an unlike prompt (Q17); a fixed launch headroom makes reps agree (R16, its reproducibility half) | **Adopt** (opt-in `LLAMA_MOE_PIN_ONLINE=<N>`; the fixed-headroom harness). H1-H4 hold, H1 and H2 narrowly | warm vs file profile +0.65, -0.16, +0.83, +0.90 ms; over tokens 3-1022 -0.47 and -0.54 ms vs address order (predicted -2, -1), about 3 s per run behind the file profile at the default cap (6-7 s at 15000 MiB); out of domain 6.2% faster than the file profile warm, 0.64 s ahead end to end; reps within 0.8%, drift slope +0.011; 2.0-12% of the pageable expert copies fault under profile pinning (0.9% address order); correctness 11/11 | [EXP-0006.md](experiments/EXP-0006.md) |
| EXP-0007 | 2026-11-01 | One `PrefetchVirtualMemory` call per layer over the missed experts' pages beats faulting them in one by one (R12); the pageable copies that fault are the ones not read for long (Q18); less launch headroom slows prefill and raises faults (R16b) | **Adopt** (opt-in `LLAMA_MOE_PREFETCH=2`, probed by working set). H1 falsified; H2-H4 hold | gate G: prefetch then copy 0.27x the faulting copy (cold, 3 experts); warm profile -2.59 ms (-6.2%), address order -1.74 (-3.9%), mode 1 -0.96 and +2.03; cold unpinned mode 1 -12.91 ms (-16.5%); 99.9% of the remaining faults are first reads since the load, re-reads essentially never fault; 1 GiB less headroom +0.5-0.6 s prefill, +0.93 ms warm; correctness 14/14 | [EXP-0007.md](experiments/EXP-0007.md) |
| EXP-0008 | 2026-12-14 | After the merge of upstream `0da2b846c`: the slot maps in pinned memory save 1.2 to 1.6 ms per token warm (R14a); upstream's ClassLRU as a same-build B1 arm; a configuration log | **Reject** (pinned maps, removed); **Adopt** (opt-in `LLAMA_MOE_CACHE_POLICY=classlru`, the `env` log, `moe-bench/env.sh`) | pinned maps: map wait 28 -> 0.8 us but warm +1.0 to +2.5 ms per token (both reps), B2 +1.1% inside the spread; ClassLRU exact against its port at 7/7 sizes, beats the shipping SLRU 4/4 traces from 586 MiB up (+0.2 to +5.0 points), loses 4/4 at 256-384 (-0.7 to -2.8); B1 14/14 exact, correctness 19/19 | [EXP-0008.md](experiments/EXP-0008.md) |

| EXP-0009 | 2026-12-15 | R22: ClassLRU in the groups with slots for one token's experts or more, the sampled SLRU below, as the default | **Adopt** (the hybrid default; `LLAMA_MOE_CACHE_POLICY=slru` or `classlru` forces one) | B1 32 of 32 traces exact group by group; ties at 256-586 MiB, wins 4/4 traces at 645-2048 (+0.2 to +5.0 points, 0.3 to 8.4% fewer bytes); 610 MiB -0.84 on `prompt_c` (hypothesis fails there); B2 2048 MiB +5.7% (both blocks); 1024 tokens at 1024 MiB -5.0%; B3 22/22 | [EXP-0009.md](experiments/EXP-0009.md) |

| EXP-0010 | 2026-12-15 to 16 | R24: what a Codey turn costs on the server Codey runs (B8): a read costs per ubatch, reading is 30 to 60% of an agent session, and which requests read an old prompt again | **Adopt** (measurement; no code change). H4 fails for one of two cut moves | reading 46.5 to 46.8% of a 65-request session (4 launches, reads within 1.6%); an append of 81 to 1,148 tokens costs 1.2 to 2.4 s and uploads 7.0 to 14.0 GiB, read s = 0.04 + 0.160 x GiB (r2 0.91); 2,458 GiB on the link per session; hit rate 61.89% at 3072 MiB; a 20-word prompt reads 1.8x as fast as code (0.43x the bytes); prompt cache +3.8 GiB, available RAM median 0.5 to 0.6 GiB | [EXP-0010.md](experiments/EXP-0010.md) |

| EXP-0011 | 2026-12-16 | R25: settings of Codey's server that need no new code, each a launch of B8: the probed prefetch, pinning by use, a smaller prompt cache, a larger pin cap, `-ub 4096`, and combinations | **Reject** as a source of speed: H1, H3, H4, H5 fail, H2 holds in one launch of three and with a file profile in one of two, H6 holds for a combination the card cannot carry. `--cache-ram 2048` proposed for memory | 20 launches by day, baseline three quiet references (1.9% and 2.1% apart); `-ub 4096`: long reads -23 to -29%, all reading -10 to -14%, 40% fewer bytes, but 575 MiB more of a card with 0.3 GiB free: file pages 32 to 83 s instead of 6.5 when a window repainted; with the cache at 2,560 MiB hit rate 57.56% against 61.84%, generation +6.3%, the sum -0.9%; prefetch -1.5% (noise); online pinning 1 to 4% of generation, a profile of the session's own trace -6.1%; pin cap 10,240 MiB reads +5.0%, generation +4.8%; `--cache-ram 2048` 1.8 GiB less private memory, both restores kept, no time; the Codey window repainting costs 6 to 30% of reading | [EXP-0011.md](experiments/EXP-0011.md) |

| EXP-0012 | 2026-12-16 | R31: the experts pinned by a profile of another coding session (session 2 of `agent_session.py`), of B8 itself and of prose, on B8; and whether the coverage of a profile, computed offline from traces, tells its gain | **Adopt** (measurement; no code change). H1 to H4 hold by their rules; H4 as a ranking only | 14 timed launches by day (9 planned, 5 added; one spoiled); generation per token against the default pinning: own profile -5.6% (-5.9% with a third launch), another session's -4.4% (-4.8%), prose -1.8% (-1.9%); reads unchanged by the two coding profiles; coverage of B8's selections 81.9 / 79.3 / 52.9% against 41.8% by default; references 4.9% apart in generation; a profile of Codey's own traffic proposed, not applied | [EXP-0012.md](experiments/EXP-0012.md) |

| EXP-0013 | 2026-12-20 | R32: the server keeps its own pin profile (`LLAMA_MOE_PIN_COUNTS`: counts of small-batch selections, pinned by at the load, saved every 1,024 batches because Codey kills its server) | **Adopt** (the patch). H1 to H5 hold; H6 fails by its rule: Codey's deploy binary was 0.2% (generation) and 0.5% (reading) under the fastest of four references of the new build, one launch (Q31) | 10 timed launches of B8 at night on a server built from this tree, references 1.1% apart; with the counts of another session generation -4.7% per token (-4.2, -4.9, -4.9), with that session's trace as the profile -4.4%, reads -0.3% and +0.4%; the counts file equals its trace expert by expert (2,488,000 selections), a hard kill after 1,651 small batches leaves the first 1,024 in a whole file that loads; B3 24 of 24; the file is 38 KB against a trace of 14 MB; the new build and the variable proposed for Codey, not applied | [EXP-0013.md](experiments/EXP-0013.md) |

Next: the user's decision first. For
Codey, both proposed and not applied: the new build in place of the deploy
binary, and `LLAMA_MOE_PIN_COUNTS` in the user environment. Then Q31 (is the
new build as fast as the deploy binary with the variable unset: four launches
of each), Q28 (what the desktop holds of the card; needs the user), R26 (what
is read again) and Q24 with R27 (the bytes of a read batch). The older
priority 1 (R23, R12b, R20) stands behind them.

## Dependency graph

Which experiment each later one rests on, so that invalidating one shows what
else falls with it.

```
EXP-0000  (frequency victim below the crossover; pinning inconclusive)
   |
   +-- EXP-0001 (R1: simulator revalidated on d854d98b; traces committed)  DONE
          |
          +-- EXP-0002 (R2: cyclic-distance victim score)  DONE
          |      ^-- Q2 per-layer breakdown chose the candidate, ruled out budgets
          |      |
          |      +-- EXP-0003 (R6: 32 sampled slots)  DONE
          |      +-- Q10 (distance term above the crossover too?)  <- needs more traces
          +-- R3 (ramp the crossover switch)
          +-- Q7 (layer-to-layer prediction)  <- uses EXP-0001's traces

EXP-0004  (timeline: no overlap; faults, staging, DMA)  DONE
   |      ^-- rests on EXP-0003's binary and the B1 rebase check only
   +-- EXP-0005 (R11 profile pinning to the budget; R10 in part; R5 as an arm)  DONE
          |      ^-- profile and offline coverage from EXP-0001's traces
          |
          +-- EXP-0006 (R17 online profile; R16 reproducibility half; Q17 one prompt)  DONE
          |      ^-- coverage replay from EXP-0005's simulator on two new traces
          |      |
          |      +-- EXP-0007 (R12 probed batch prefetch; Q18 attribution; R16b one level)  DONE
          |      |      ^-- copy log joined with the selection trace
          |      |      |
          |      |      +-- R12b (probed prefetch unpinned, 15000 MiB, story; the default)
          |      |      +-- R20 (read never-read pageable experts off the decode thread)
          |      |      +-- Q21 (what takes the load's pages)
          |      +-- R18 (hybrid profile: file at load, online re-rank)
          |      +-- R19 (deferred residency cost of registration)
          |      +-- R16b (prefill against launch headroom; one level in EXP-0007)
          +-- R13 (copy stream + next-layer prediction) <-- Q7 supplies the predictor
          +-- R14 (per-layer round trip)
                 +-- EXP-0008 (R14a pinned slot maps: rejected; Q22)  DONE

EXP-0008  (ClassLRU arm, exact against moe-cache-tune.py's port)  DONE
   ^-- B1 on hardware; prompts b, c, d re-traced by their shipping runs
   +-- R22 (ClassLRU above one token's experts, the sampled victim below)
          +-- EXP-0009 (the hybrid default)  DONE
                 +-- R23 (map the switch near one token's experts)
                 +-- Q23 (spread of the 2048 MiB 1024-token runs)
```

R4 (separate pinning from page residency) depends on EXP-0000 and on the
EXP-0004/0005 splits of the pinning gain, not on the simulator, and is blocked
on hardware, see OPEN_QUESTIONS.md Q3. R5 (`--load-mode none`) ran as an arm of
EXP-0005.

**Everything downstream of EXP-0001 inherits its traces.** If the branch is
rebased again, run the B1 2048 MiB router check first (KNOWLEDGE_BASE.md,
Standing practice). Only if it does not reproduce must the traces be
re-collected and the simulator re-validated before any simulated figure from R2
or R3 can be quoted - that is what EXP-0001 had to do for EXP-0000's work. The
check decodes the `prompt` trace only. It reproduced on `a4699400e`,
`5df437a57` and `2ca33f0d7`.

## Validity conditions

Each finding's dependence on this particular setup, so that no result is carried
to a context it was never tested in.

| Finding | Depends on |
|---|---|
| Frequency victim wins below the crossover | **Skewed routing** (hottest 8 of 256 experts take 25.9 to 33.2% of selections, hottest 64 take 79.1 to 85.1%). A model with fewer experts per layer or flatter routing should show less. EXP-0001's `prompt_d`, the multilingual trace, is the flattest and still gives the largest margin over full LFU, which is weak evidence that the effect survives flatter routing. Also depends on the cyclic layer sweep, a property of generation, not of prefill. |
| The crossover sits at 1.0 slots per token | The cyclic sweep. Holds per cache group, not globally. |
| Counter aging is required | Multi-topic sessions. A single-topic session would tolerate no aging; a four-topic 1024-token session loses 6 to 9 points without it. |
| Uploads never overlap compute (Finding 4) | **The code**, not the hardware: one stream and two host waits per MoE layer. Holds for any model and GPU until the scheduling changes. |
| Warm, DMA is the largest part of a token (Finding 9) | **This link** (PCIe 4.0 x8) against **this compute** (RTX 4060 Ti) and **this quantization**, and a cache large enough to be warm. A wider link or a slower GPU moves the balance. |
| Cold short runs are dominated by page faults (Finding 9) | **This host's RAM/working-set ratio** (31.11 GiB against 18.32 GiB) and its disk (about 175 us per 64 KiB fault). A host that keeps the model cached would not show it. Also on the page-cache state left by the previous process. |
| Pageable DMA at 8.2 GB/s when the host stages concurrently | **This host's memory system and driver** under WDDM. Untested elsewhere. |
| Pinning gains | **This host's RAM/working-set ratio**. EXP-0004 split them (cold: 78 to 86% avoided faults; warm: mostly DMA contention), EXP-0005 at 98% pinned (warm: 86% DMA rate and fast-copy idle, 13% faults), but whether pinning pays when nothing faults still needs a host with more RAM. |
| Profile order beats address order (Finding 11) | **A pin budget below the expert bytes** (about 15 of 18.3 GiB here, the Windows pinned budget). With room to pin everything, order does not matter. Also on a profile that covers the run's routing: held out by prompt but from the same domain, and the run prompt is the best covered of four. |
| The online profile matches the file profile warm (Finding 12) | **A file profile from the same kind of text.** Out of domain it was 6.2% faster than the file profile (one prompt, which changed topic and register together). Its up-front cost (about 3 s per 1024 tokens at the default cap, 6-7 s at 15000 MiB) depends on N and on how slow the pageable passes are, so on the page-cache state and the headroom. |
| The pageable remainder under profile pinning faults more per byte (Finding 12) | **This host's RAM/working-set ratio** and the headroom left after pinning. With RAM to keep the whole file cached, the pageable experts would stay resident and the difference should vanish (level 4). |
| Faults left under pinning are first reads; a probed batch prefetch removes them (Finding 13) | **This host's RAM/working-set ratio and the launch headroom** (the file's last 2.1 GiB never stays resident at about 19.5 GiB available, and its head is lost in file order as the run grows), **the file's tensor order**, and **Windows**: `PrefetchVirtualMemory` blocks until its reads finish and the probe uses `QueryWorkingSetEx`; elsewhere `llama_prefetch` is `madvise(MADV_WILLNEED)` and the probe is skipped (untested). With RAM to keep the file cached there would be little to prefetch. One prompt, the default pin cap. |
| Byte-identical output with the cache (B3) | **The same compute device for every expert.** The cache off, or a cache group with no slots, computes those experts on the CPU, whose output diverges from the GPU's within about 65 to 110 tokens. |
| Overlap bound 9.4 ms/token (Finding 10) | The per-layer compute and upload times of this model on this GPU and link; scales with them. |
| Byte-identical inertness above the crossover | Construction, not measurement luck - the branch sets `n_sample = 0` there. Holds for any model. |
| The cyclic-distance victim score (Finding 7) | **The layer sweep being cyclic**, which is a property of generation in any MoE model, so this is the least model-specific result here. It still rides on the same skew as Finding 3, since the score is `dist/use`. It does nothing for prefill, which bypasses the cache. |
| Per-layer budgets being pointless (Finding 8) | **A shared slot pool per cache group** plus a frequency-scored victim. A model whose layers were in separate pools, or a policy without use counters, could still gain from explicit budgets. |

## Conventions

- One experiment per hypothesis, on its own commit or checkpoint.
- Raw results to `research/results/experiments/EXP-XXXX/`, JSON or CSV, never
  overwritten and never silently replaced.
- Correctness gate (BENCHMARKS.md B3) before any performance claim is accepted.
- Negative results get the same write-up as positive ones; see
  FAILED_APPROACHES.md.
- An experiment that changes generated output, with every expert computed on
  the same device, is a bug, not a trade-off.
