# KNOWLEDGE BASE

Consolidated technical reference for running MoE models larger than VRAM on this
machine. Every claim carries an evidence level; nothing below level 1 may be
quoted as a fact.

## Evidence levels

1. **Reproduced locally** under controlled benchmarks on this machine.
2. **Upstream or published** - implemented in llama.cpp master, or in a
   published technical source.
3. **Third-party report**, not independently reproduced here.
4. **Theoretical** - reasoning or extrapolation only.

Provenance: findings 1 to 6 consolidate `moe-bench/RESULTS.md`, which is the
primary record and holds the full tables. Section numbers below refer to it.
Findings 7 and 8 come from EXP-0002 and 0003, findings 9 and 10 and the rewrite
of Finding 4 from EXP-0004, Finding 11 and the rewritten correctness invariant
from EXP-0005, Finding 12, Finding 11's online figures and three
measurement-discipline entries from EXP-0006, two more entries and a
router check from the 2026-11-01 merge check
(`research/results/baseline/rebase-2ca33f0d7/`), and Finding 13 and two
entries from EXP-0007. Findings 16 and 17 and two entries come from EXP-0010,
the first measurement on a server in Codey's configuration.
RESULTS.md measured on two bases: `78a8ae1` (sections 1-11) and `d854d98b`
(section 12). Where they differ, the `d854d98b` figure is the one to use. The
base has since moved to `a91eab67d` (merge `2ca33f0d7`), and the router check
(Standing practice) has reproduced exactly on every move since `d854d98b`.

---

## Finding 1: the upstream expert cache returns nothing below one token's experts

**Level 1.** Reproduced on hardware on both bases.

The MoE expert cache already in master (`src/llama-moe-cache.cpp`,
`--moe-cache-mib`) keeps host-resident experts in a per-device SLRU. Expert
selection during generation is a cyclic sweep over layers 0..39, then back to
layer 0 for the next token. When the cache holds fewer slots than one token
needs, LRU evicts each expert shortly before the next token asks for it: textbook
LRU thrash.

Generation-only hit rate, 255 greedy tokens on `moe-bench/prompt.txt`, from the
cache's own counters on base `d854d98b` (RESULTS.md section 12):

| cache MiB | slots per token | upstream hit | upstream uploaded |
|---:|---:|---:|---:|
| 384 | 0.66 | **0.00%** | 145030.88 MiB |
| 528 | 0.90 | 1.04% | 143422.10 MiB |
| 586 | 1.00 | 20.93% | 114692.98 MiB |

The cache still occupies its VRAM while returning nothing. Upstream already
detects this condition and logs a warning, so the threshold needs no new tuning
constant.

**Key scale for this model: the experts of one token across all 40 layers are
586 MiB.** Cache sizes are therefore also quoted as "slots per token" =
cache slots / experts used by one token.

## Finding 2: routing is strongly skewed, so a small resident hot set pays

**Level 1.** From `moe-bench/trace_stats.py` over four traces, averaged over
layers. Re-measured on `d854d98b` by EXP-0001; the `78a8ae1` ranges are kept for
comparison.

| hottest k experts of a layer (of 256) | `78a8ae1` | **`d854d98b`** | `prompt_d` alone |
|---:|---:|---:|---:|
| 8 | 31 - 33% | **25.9 - 33.2%** | 25.9% |
| 16 | 46 - 47% | **39.1 - 46.8%** | 39.1% |
| 32 | 64 - 66% | **57.0 - 65.7%** | 57.0% |
| 64 | 83 - 85% | **79.1 - 85.1%** | 79.1% |

The hot set exists; recency cannot find it under thrash, frequency can. This is
the mechanism behind Finding 3.

**The wider range is entirely `prompt_d`**, the multilingual translation task;
the other three traces sit inside the old ranges. Even `prompt_d` is strongly
skewed - 79.1% from the hottest 64 of 256 against 25% for uniform routing - and
it is where the sampled victim beats full LFU by the widest margin. The cause is
that greedy decode diverges between the two bases, so the traces cover
**different generated text**, and a multilingual continuation drifts most. Do
not requote the old narrow ranges.

Token-to-token overlap within a layer, which is what rules out a previous-token
prefetch, also shifted up slightly: **31.4 to 38.7%** at a lag of 1 token
(`78a8ae1`: 31 to 37%) and **19.6 to 25.3%** at a lag of 8 (19 to 23%). Still far
below the 79 to 85% the hottest 64 deliver, so FAILED_APPROACHES.md's rejection
stands.

## Finding 3: a frequency-aware victim recovers 8.7 to 26.5 points below the crossover

**Level 1.** Reproduced on hardware on both bases. It must be switched off above
the crossover. **Superseded in part by Finding 7**, which adds a distance term to
the same victim and gains a further 1.74 to 2.94 points; the switch and
everything else below are unchanged.

The branch change (`3db731656`, about 45 lines inside the existing
`moe_cache_slru`): the victim becomes **the least used of 16 uniformly sampled
slots**, with one `uint32_t` use counter per (layer, expert) (40 KiB for this
model) halved every `8 * n_slots` fills. Enabled **only** when
`n_slots < experts of one token`; above that the code path is byte-for-byte the
old one.

On base `d854d98b`, 255 greedy tokens (RESULTS.md section 12):

| cache MiB | upstream hit | branch hit | PCIe traffic |
|---:|---:|---:|---:|
| 384 | 0.00% | **21.32%** | **-21.3%** |
| 528 | 1.04% | **27.53%** | **-26.7%** |
| 586 | 20.93% | **29.64%** | **-11.0%** |

Above the crossover the two arms are **byte-identical** - same hits, same
misses, same uploaded bytes to the hundredth of a MiB at 645, 1024 and 2048 MiB.
That inertness is measured, not assumed, and those rows serve as the control for
every throughput claim.

Three sub-results, all level 1:

- **Sampling must be uniform over the whole cache.** Sampling the LRU end
  recovers 1.1% at 256 MiB against 14.2% for uniform sampling, because the LRU
  end is exactly where the entries about to be reused sit.
- **The crossover is real and sits at 1.0 slots per token.** Forcing frequency on
  everywhere costs 2 to 3 points above it (33.84% vs 35.50% at 1.10, 58.71% vs
  61.65% at 3.49).
- **Counter aging is not optional.** Without it, a 1024-token four-topic session
  loses 6 to 9 points, and at 0.99 slots per token it is *worse* than upstream.

## Finding 4: uploads are serialized with compute, and each copy runs below the link rate

**Level 1** (EXP-0004's CUDA timeline), **level 2** for the mechanism (the
code). **Rewritten by EXP-0004.** The earlier version read the effective-rate
table below as link rates and said compute overlaps the copies; **both were
wrong.**

**Nothing overlaps.** Copy/compute overlap is **0 ns in every token** of 15
traced runs. Expert copies, CUDA graphs and kernels share one stream, and per MoE
layer the host runs graph, sync, 32-byte router read-back, sync, expert copies,
next graph. That is 80 syncs per token, 109 `cudaStreamSynchronize` in all with
the input and logits syncs (114 at 256 and 586 MiB). ARCHITECTURE.md "One
generated token, in order" has the code path.

**Measured copy rates** (CUPTI, GPU side of each copy):

| path | GB/s | note |
|---|---:|---|
| pinned | **12.8** | 81% of the 15.75 GB/s raw PCIe 4.0 x8 rate; returns to the host at once |
| pageable, host not staging the next copy | 12.9 to 13.1 | |
| pageable, host staging the next copy | **8.2** | 21.7 of 26.3 ms of DMA per token at 2048 MiB |
| pageable, page not resident | 0.32 to 0.50 (host side) | a hard page fault, about 175 us per 64 KiB; Finding 9 |

So a pageable copy is not slow because of the staging copy as such but because
the host's staging of the next copy slows the current DMA by about 37%; whether
through host memory bandwidth or the driver's path is untested. The "~14 GB/s
usable" figure quoted in earlier documents was never measured.

**Effective rate, uploaded bytes over whole-token time.** On `d854d98b`
(RESULTS.md section 12):

| cache MiB | MiB uploaded per token | tok/s | GB/s |
|---:|---:|---:|---:|
| 384 | 568.7 | 5.71 | 3.40 |
| 528 | 562.4 | 7.24 | 4.27 |
| 586 | 449.8 | 10.07 | 4.75 |
| 645 | 398.4 | 12.15 | 5.08 |
| 1024 | 344.6 | 15.02 | 5.43 |
| 2048 | 227.6 | 22.10 | 5.27 |

The denominator includes compute, page faults, staging and syncs, so these are
**not link rates, only loose lower bounds on the copy rate**. They remain right
as what they are: the rate is near-constant across a 2.5x range of bytes, which
is why cutting bytes converts almost linearly into tokens per second. EXP-0004 confirms
the shape - warm, DMA is the largest single part of a token (Finding 9).

Registering the mmap'd expert pages with `cudaHostRegister` (`c71dee331`,
opt-in, capped at RAM/4, `LLAMA_MOE_PIN_MIB` overrides) makes them pinned. Sweep
at a 1024 MiB cache where the eviction change is inert, on `78a8ae1`
(RESULTS.md section 7):

| pin cap | actually pinned | share of 18760 MiB | tok/s | vs pageable |
|---|---:|---:|---:|---:|
| off | 0 | 0% | 9.32 | - |
| 2048 MiB | 1954 MiB | 10% | 8.47 | **-9%** |
| 4096 MiB | 3986 MiB | 21% | 9.70 | +4% |
| 8192 MiB | 8162 MiB | 44% | 13.61 | **+46%** |
| 16384 MiB | 15266 MiB | 81% | 17.53 | **+88%** |

**Read the +88% as confounded.** Locking the pages both removes the staging copy
and stops the mmap page-cache misses that this 31 GiB machine suffers against an
18.32 GiB working set. Low coverage is mildly counterproductive: it spends RAM
without covering enough to pay for itself. Spread here was +-25 to 45%, the
widest of any measurement in the project.

**EXP-0004 split the gain at 42% pinned** (level 1; cold rows: means of two
128-token reps per arm; warm row: one 1024-token rep per arm):

| regime | pinning saves | page faults | DMA rate | staging |
|---|---:|---:|---:|---:|
| cold, 2048 MiB, 128-token runs | 42.1 ms/token | 36.3 | 3.7 | 2.0 |
| cold, 1024 MiB | 44.6 | 35.0 | 5.6 | 3.8 |
| warm, 2048 MiB, tokens 387-1022 | 9.6 | 2.8 | 5.4 | 1.5 |

Cold, **78 to 86% of the gain is avoided page faults**; warm, most of it is the DMA
rate, which is the removal of staging contention. What still needs a host with
more RAM (OPEN_QUESTIONS.md Q3) is whether pinning pays when nothing faults.
**Pinning is capped near half of RAM on Windows**: the driver charges pinned
pages to a shared budget of **about 15 GiB here** (EXP-0005: `cudaMallocHost`
refused at 15360 MiB after granting 14848 in 512 MiB chunks; 15243 to 15266 MiB
were granted at other times). That is 81% of the expert bytes.

**EXP-0005 split it again with 80% of the expert bytes pinned** (98% of warm
upload bytes) (warm, tokens 387-1022, profile order at 14924 MiB against
pageable): of the 16.52 ms saved, DMA plus fast-copy idle is 14.17 ms (86%) and
slow-copy (fault) idle 2.08 ms (13%). Pinned copies ran at 12.75 to 12.85 GB/s
(11.9 to 12.0 in prof7842); pageable ones at 8.5 to 8.9 GB/s in off, the
address-order arms and none and 10.5 to 11.3 in the profile arms, although
prof7842 makes more pageable copies per token (120, 49 MiB) than addr15000 (112,
45 MiB) or none (107, 41 MiB). Which pages to pin mattered as much as how many:
Finding 11.

## Finding 5: prompt processing is uncached by design

**Level 1** for the measurement, **level 2** for the intent.

A 54-token prompt pushed **5696.85 MiB** over PCIe with zero cache reuse
(5707.74 MiB on `d854d98b`). Ubatches above `max_batch = 32` bypass the slot map,
and nothing populates the cache from the prefill. This is deliberate upstream:
large batches touch most experts of a layer and would evict the generation hot
set. Upstream PR #30594 attacks exactly this.

EXP-0001 recorded the large-batch counters for all four prompts, which are all
32 to 41 words. The cost is **not** proportional to prompt length alone:

| prompt | words | large-batch uploads | MiB |
|---|---:|---:|---:|
| prompt (technical prose) | 41 | 6315 | 5707.74 |
| prompt_b (C++ code) | 32 | 5904 | 5153.51 |
| prompt_c (history summary) | 35 | 6462 | 6065.68 |
| prompt_d (translation) | 37 | 6978 | 7003.48 |

`prompt_d` costs 36% more than `prompt_b` for 5 more words, which is the same
flatter routing that widened Finding 2's range: a prompt that touches more
distinct experts pays more in the uncached prefill. The `prompt` row reproduces
the separately measured 5707.74 MiB exactly.

These are generation-run prefills of a short prompt, not the `-p 512` sweep,
which is still untabulated (OPEN_QUESTIONS.md Q8).

## Finding 7: the layer sweep is cyclic, so the next use of a layer is known, not predicted

**Level 1.** EXP-0002, hardware and simulator.

Generation sweeps the layers of a cache group in order, so a layer visited `ago`
calls back comes again in `m - ago` calls, where `m` is the group's layer count.
The layer the sweep just passed is therefore **furthest** from its next use and
the layer just ahead of the sweep is **nearest** - and the nearest is what plain
LRU evicts first, which is the thrash of Finding 1 stated exactly.

Weighting the sampled victim's use count by that distance (maximise `dist/use`,
approximating Belady's "furthest next use" as
`dist(layer) / P(expert picked at that layer)`) beats use count alone:

| MiB | upstream | EXP-0000 policy | with distance | **+ 32 samples** | total gain | traffic vs EXP-0000 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.00% | 13.40% | 16.34% | **17.00%** | +3.60 | -4.1% |
| 384 | 0.00% | 21.32% | 23.16% | **24.03%** | +2.71 | -3.4% |
| 528 | 1.04% | 27.53% | 29.30% | **29.96%** | +2.43 | -3.4% |
| 586 | 20.93% | 29.64% | 31.38% | **31.91%** | +2.27 | -3.2% |
| 645, 1024, 2048 | - | - | byte-identical | byte-identical | 0 | 0% |

Sign-consistent on all four traces at all eight simulated sizes (+1.06 to +2.73).
Costs 320 bytes for this model and no new tuning constant: the distance comes
from the group's layer count, which the cache already knows.

**Sample count (EXP-0003).** Raising the sampled slots from 16 to 32 adds +0.53
to +0.86 of the above. The curve saturates near 48 to 64 - marginal gain per
doubling is +1.40 (8->16), +0.62 (16->32), +0.21 (32->64), **-0.04** (64->96) -
and 32 was chosen as three quarters of the gain for half the work. Sampling
nearly the whole cache still beats exact LFU by over 3 points at 256 MiB, so the
distance term, not sampling breadth, is what avoids the full-LFU behaviour
FAILED_APPROACHES.md rejects.

The default is **not** clamped to `n_slots`. The small cache groups hold only 9
to 22 slots below the crossover, and oversampling them with repeats raises
coverage rather than wasting work (16 draws from 9 slots cover about 83% of them
against 63% for 9 draws). Clamping is the obvious optimization and would make the
policy slightly worse. Note that `LLAMA_MOE_CACHE_SAMPLE` *does* clamp, so the
A/B toggle is not exactly the shipping policy on a small group; EXP-0003 bounded
that asymmetry at 0.02 points.

**Above the crossover the distance term would help, and is still switched off.**
Forced on, hardware gives **+2.10** points at 1024 MiB and -0.15 at 2048
(simulator: +2.12 and -0.36). It is not shipped because the gain is not
sign-consistent across the four traces and because inertness there is what the
control rows depend on. OPEN_QUESTIONS.md Q10.

It is kept **off above the crossover** even though it helps there, because the
gain is a wash rather than a sign-consistent win and inertness above the
crossover is what the control rows depend on. See OPEN_QUESTIONS.md Q10.

Correctness is independent of the cyclic assumption: in a non-cyclic order
(prefill) `dist` becomes an arbitrary but bounded weight, and the "cannot evict
what this request needs" rule and the LRU fall back are untouched. Only the
quality of the choice degrades.

## Finding 8: layers differ enormously in cacheability, and the policy already tracks it

**Level 1.** EXP-0002, from the per-layer breakdown at 528 MiB over four traces.

Per-layer hit rate under the shipping policy ranges **1.84% to 49.04%** (stdev
10.69) and is almost perfectly explained by that layer's routing skew:

| pair | Pearson r |
|---|---:|
| top8 share vs hit rate | **+0.979** |
| top64 share vs hit rate | +0.944 |
| distinct experts vs hit rate | **-0.924** |
| top64 share vs gap to Belady | -0.218 |

The earliest layers are nearly uncacheable: layer 0 routes over 236 of 256
experts with 13.3% from its hottest 8 and gets 1.84%, while layer 20 takes 95.0%
from its hottest 64 and gets 49.04%.

**The gap to Belady, by contrast, is near-uniform** (14.49 to 27.50, stdev 3.23;
the worst 8 of 39 layers hold 24.7% of it against 20.5% for a uniform spread).
Two consequences:

1. **Per-layer slot budgets are not the lever.** A shared pool with a
   frequency-scored victim already allocates slots by cacheability - that is what
   `r = +0.979` means - so there is little left for an explicit budget to win.
2. The residual loss is a **timing** loss shared by every layer, not an
   allocation loss concentrated in some. That is what pointed at Finding 7 and is
   why it worked.

## Finding 6: a large gap to offline optimal remains everywhere

**Level 1** (simulated; the simulator is validated to exact hit and fill counts
against llama.cpp on both bases).

Belady at the same slot count, re-measured on `d854d98b` by EXP-0001:

Simulated, mean of four traces. "branch" is EXP-0000's policy, "+dist" adds
Finding 7:

| cache MiB | upstream | branch | **+dist** | Belady | gap closed by +dist | Belady on `78a8ae1` |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.00% | 15.94% | **18.68%** | 32.01% | 58% | 31.86% |
| 384 | 0.00% | 24.17% | **26.21%** | 43.51% | 60% | 43.35% |
| 528 | 1.18% | 30.42% | **32.33%** | 51.65% | 62% | 51.53% |
| 586 | 24.54% | 32.42% | **34.29%** | 54.07% | 33% | 53.93% |
| 645 | 35.89% | 35.89% | 35.89% | 56.31% | 0% | not tabulated |
| 1024 | 44.67% | 44.67% | 44.67% | 64.96% | 0% | 64.74% |
| 2048 | 61.85% | 61.85% | 61.85% | 77.48% | 0% | 77.30% |

With the distance term the policy closes 58 to 62% of the gap at 256 to 528 MiB,
33% at 586, and none of it above the crossover where it is inert by design.
A large gap remains everywhere - Belady still gets 32.01% where the policy gets
18.68% at 256 MiB. This is the headroom a profile-driven resident hot set
(#30594) aims at.

## Finding 9: a generated token is mostly the host waiting - on page faults when cold, on DMA once warm

**Level 1.** EXP-0004, CUDA timelines of every generated token.

GPU compute is **12.7 to 12.9 ms per token** in every configuration, whatever the
cache size or pinning. Everything else is DMA and GPU idle while the host thread
waits:

| 2048 MiB cache | ms/token | compute | DMA | idle | of which page faults |
|---|---:|---:|---:|---:|---:|
| pageable, 128-token fresh process | 139.6 | 12.9 | 26.3 | 100.3 | 91.7 |
| pinned 42%, 128-token fresh process | 97.5 | 12.9 | 22.6 | 62.0 | 55.4 |
| pageable, warm (tokens 387-1022) | **56.2** | 12.8 | 27.1 | 16.1 | 6.7 |
| pinned 42%, warm | **46.6** | 12.8 | 21.8 | 11.9 | 3.9 |
| 586 MiB pageable, warm | **77.7** | 12.8 | 43.5 | 21.3 | 6.3 |

(Every row also carries 0.1 ms of logits read-back.)

**The slow copies are hard page faults on the mmap'd expert pages.** Their host
rate is bimodal with the slow peak at about 175 us per 64 KiB cluster, read
synchronously; their bytes match the disk reads during decode (6.18 against
6.29 GiB at 2048 MiB pageable, per-second correlation 0.999); they fall at the
same positions in repeated runs; and pinned runs fault in proportion to the bytes
left pageable.

**They behave like first touches and die away over about 400 tokens**: in the
1024-token run, 2048 MiB pageable goes from 118.8 ms per token in tokens 3 to
130 to 52.1 to 59.7 from token 387 on. So **a cold 128-token CLI generation is
2.1 to 2.5x slower per token than tokens 387 to 1022 of the same configuration**
(2.5x at 2048 MiB pageable, 2.1x at 586 MiB and with 42% pinned), and in
EXP-0004's state (no eviction, 16.5 to 18 GiB available) the decode of a short
request is dominated by disk, not by PCIe; after an eviction at 19.7 to 21.1 GiB
available it is not (EXP-0005: DMA 26.1 ms against 15.2 ms slow-copy idle,
pageable tokens 3-130).

**Warm, DMA is the largest component (47 to 56%)**, compute 16 to 28%, idle 25 to
29%. The faults never quite stop (2 to 5 per token late in a run, in bursts),
and whether those are first touches or re-faults after the OS dropped a page was
not known. EXP-0007 (Finding 13): under pinning at the default cap they are
first reads, each pageable expert's first since the load; re-reads essentially
never fault. The unpinned warm case was not rerun.

**The OS keeps part of the model cached between processes** after a pinned run:
pageable runs that followed one prefilled in 3.7 to 7.3 s instead of 13.4 to
13.8 s. That is a measurement hazard (see "Measurement discipline").

**EXP-0005 refines this** (level 1 for the observations, level 4 for the
mechanism). Even with the model evicted before launch (0 to 7 of 256 probed
pages cached), the load's whole-file prefetch read 19.05 to 20.38 GiB before
prefill, and 19.5 to 20.8 GiB had been read in all before decode, so tokens
3-130 were early, not cold: 0.04 to 1.47 GiB of disk reads, and the excess time
there (pageable: slow-copy idle 15.22 against 3.00 ms warm) is not yet split
between hard faults and soft (transition) faults, about 8600 per token pageable
against 135 to 142 with no file-backed experts. Prefill took 1.55 to 3.02 s with
37 to 604 slow copies at 19.7 to 21.1 GiB available, and the slow experts were
the file's unread tail (layers 36 to 39). Hypothesis: prefill faults scale with
available RAM through how much of the file the load leaves unread. It does not
by itself explain EXP-0004's 13.4 s regime, where all 40 layers faulted (ROADMAP
R16 tests it).

## Finding 10: bounds on the remaining levers, warm 2048 MiB

**Level 1** for the per-layer times these rest on, **level 4** for the
projections, which are arithmetic over them. EXP-0004. Base: tokens 387 to 1022
(56.2 ms). On the best window (tokens 771 to 898, 52.1 ms) the overlap bound is
9.3 ms (18%) and full pinning about 34 ms (+53%).

| lever | bound on the gain | condition |
|---|---:|---|
| pin every expert | about **-22 ms** (56.2 -> about 34.6) | needs 18.3 GiB locked; **not possible on this host** |
| pin up to the WDDM cap (about 15000 MiB) | about **-17 to -18 ms** (-> about 38 to 39) | possible now; address order leaves layers 33 to 39 (and layer 32's up tensor) pageable, about 18% of warm traffic |
| overlap upload with compute, perfect next-layer prediction | **-9.4 ms** (17%); -10.4 with unlimited lookahead | copy stream plus prediction; at 70-90% recall still 8.9 to 9.2 |
| the same, after full pinning | about -9 of about 35 (26%) | the levers compound toward about 25 ms |
| per-layer host round trip (sync, read-back, plan, slot-map copy, launch) | **-2.6 to -3.4 ms** | 65 to 86 us per layer; about 10% of a pinned token |

**Overlap's ceiling is not compute's 12.8 ms**: split `S(39)`, which ends in the
LM head, takes 2.1 ms after the token's last upload, 3.3 to 3.5 of 40 layers per
token upload nothing, and a typical layer computes for 270 us against a median
upload of 588 to 654 us, so compute is the short side in about three layer
visits of four. The two closest measurements of prefetch alone (ProMoE 1.09 to
1.17x inside llama.cpp, Speculating Experts 9 to 14% on Qwen3-30B-A3B), 8 to 15%
of token time, are about half to most of this ceiling.

**So on this host the host's memory is the first lever and overlap the second**:
faults and staging contention cost more than overlap could hide, and pinning
also raises overlap's share.

EXP-0005 measured the cap lever: 36.43 ms with profile order at 14924 MiB and
39.35 with address order at 14946 MiB (matched window 387-841, where profile
order is 36.65), against a pageable 52.95 (53.52 on 387-841) in that session.
Profile order beat the projected 38 to 39 ms; address order about met it
(39.35). In gain neither reached the projected 17 to 18 ms (16.52 and 14.17 ms).
The projection was made against another session's 56.2 ms (Finding 11).

## Finding 11: pin the experts a profile selects most, not whole tensors in address order

**Level 1** (EXP-0005: 2048 MiB cache, 1024-token traced runs, two reps per arm
in ABBA order, the model evicted before every run). Level 4 where marked.

Warm, tokens 387-1022, ms per token (addr15000 on the matched window 387-841,
because one of its reps was stopped at token 841):

| arm | pinned | pageable share of upload bytes | ms/token | vs pageable |
|---|---:|---:|---:|---:|
| pageable | 0 | 100% | 52.95 | - |
| address order, default cap (RAM/4) | 7842 MiB | 50.7% | 43.97 | -17.0% |
| profile order, default cap | 7943 MiB | 22.3% | 40.42 | -23.7% |
| address order, 15000 MiB | 14946 MiB | 20.2% | 39.35 (387-841) | -26.5% (387-841) |
| profile order, 15000 MiB | 14924 MiB | **2.3%** | **36.43** (387-841: 36.65) | **-31.2%** |
| `--load-mode none` | about 15240 MiB (14.9 GiB) | 18.5% | 37.93 (387-841: 38.21) | -28.4% |

- **Profile order wins at the same MiB**: -3.55 ms (-8.1%) at the default cap,
  -2.69 ms (-6.8%) at 15000 MiB, the same sign in both rounds and in every
  128-token window. `LLAMA_MOE_PIN_PROFILE=<trace>` counts selections per
  (layer, expert) in a `LLAMA_MOE_CACHE_TRACE` file and pins expert slices, all
  tensors of an expert together, most selected first. Address order pins whole
  tensors from layer 0 up, so it leaves the top layers pageable whatever their
  traffic.
- **The offline replay reproduces the share left pageable** (a replay of the run
  prompt's own routing over tokens 16-255, not a prediction for unseen text).
  Replaying the EXP-0001 traces through the simulator and mapping each miss to
  its GGUF byte range gives the measured share to 0.1 points over the traces'
  255 tokens. Over tokens 387-1022 it drifts by up to 3.1 points.
- **At about 15 GiB pinned the desktop is near its limit.** Address order left
  243 and 814 MiB available (median, warm), and one rep was killed at 205 MiB.
  Profile order left 1764 and 2336 MiB. The pageable experts it leaves are the
  rarely selected ones, so fewer of them are in the working set at any point.
  This is cumulative, not a lower fault rate.
- **Profile order at the default cap does not match address order at 1.9x the
  memory**: +1.35 ms (+3.4%), driven by a tail of slow pageable copies.
- **Costs**: registration takes 0.26 to 0.64 s for 4881 to 7299 ranges, against
  3 to 4 ms for 50 to 96 whole-tensor ranges. Splitting copies at range edges
  adds 12 to 70 small copy calls per token, about 1% of a token.
- **It needs the copy split** (Architectural facts: the copy-edge rule), because
  every expert tensor starts off a page boundary, and neighbouring experts share
  a page.
- **`--load-mode none` is about 80% pinned, not 100%** (Architectural facts),
  and loads in 15 s instead of 6.3 to 7.5.

**Limits.** One run prompt. The profile is held out by prompt but shares its
domain, and the run prompt is the best covered of the four offline (2.1%
pageable at 15000 MiB against 4.6 to 5.7%; at the default cap 20.7% against 26.8
to 29.3%). At 15000 MiB the profile pins every expert its 765 tokens selected
at least twice, but only 207 of the 606 it selected once (8126 of its 8525
selected experts; all of them would need about 15650 MiB); at the default cap
the cutoff is 16 selections, so the default-cap result depends more on the
profile. With room to pin every expert, order would not matter. An online
profile from a run's own first 64 or 128 decode passes leaves 6.7% and 4.2%
pageable at 15000 MiB on the run prompt, tokens 387-1022 (measured in EXP-0006;
the level 4 estimate from four traces was 5.5 to 7.6% and 2.8 to 4.2%). Finding
12 has what that costs and what it gains.

## Finding 12: an online profile matches a matching file profile warm, pays up front, and wins warm out of domain

**Level 1** (EXP-0006: 2048 MiB cache, 1024-token traced runs, two reps per arm
in ABBA order, 19968 MiB available at every launch held by a balloon, a
discarded warm-up run). Level 4 where marked.

`LLAMA_MOE_PIN_ONLINE=<N>` counts the selections of the run's first N decode
passes and registers the most selected experts at the start of pass N+1, up to
the same cap as the other modes. ms per token, mean of two reps:

| arm | pinned share, warm | 387-1022 | 3-1022 |
|---|---:|---:|---:|
| address order, default cap | 49.3% | 45.32 | 48.59 |
| file profile, default cap | 77.7% | 41.73 | 44.53 |
| online, N = 64 | 75.2% | 42.38 | 48.11 |
| online, N = 128 | 79.8% | 41.57 | 48.05 |
| file profile, 15000 MiB | 97.7% | 37.11 | 37.54 |
| online, N = 64, 15000 MiB | 93.3% | 37.94 | 44.59 |
| online, N = 128, 15000 MiB | 95.8% | 38.01 | 45.15 |
| story: address order | 50.9% | 36.71 | 37.68 |
| story: file profile | 65.5% | 36.17 | 37.56 |
| story: online, N = 128 | 88.4% | **33.92** | 37.69 |

- **Warm, it is within 1 ms of a file profile from the same kind of text**
  (+0.65, -0.16, +0.83, +0.90 ms), slower in both rounds in three of the four
  arms, partly a deficit after the registration that fades by about token 640
  (split post hoc; consistent with first touches, not shown directly).
- **It pays up front.** Every pass before the registration is pageable (75-92 ms
  per token), and the register calls take 0.54-0.59 s at the default cap (the
  registering pass 0.62-0.66 s). Over tokens 3-1022 it beats address order by
  about 1% (-0.47, -0.54 ms) and trails the file profile by about 3.5 ms per
  token, 2.7 to 3.2 s per 1024-token run end to end. At 15000 MiB it trails by
  7.05 to 7.6 ms per token (6 to 7 s), with one token stalled for 1.4 to 1.8 s.
- **Out of domain it wins warm.** On a children's story (one prompt, which
  changes topic and register together) the file profile leaves 34.5% of the warm
  bytes pageable against 22.3% on prompt a and gains 1.5% over address order
  (7.9% on prompt a). The online profile leaves 11.6% and is 2.25 ms (6.2%)
  faster than the file profile warm; over tokens 3-1022 the three story arms
  tie, and end to end the online run is 0.64 s ahead of the file profile's
  (break-even near token 1080 on decode alone, extrapolated) and 0.27 s behind
  address order's.
- **The pageable remainder of a profile faults more per byte.** Every slow copy
  (an expert copy below 1.5 GB/s) is pageable. The share of pageable expert
  copies that are slow is 0.9% under address order, 2.0% for the file profile
  on the story, 2.7% at the default cap on prompt a and 12% at 15000 MiB. So
  slow-copy idle does not fall with the pageable share: 3.48 ms per token for
  the file profile against 2.59 for address order, which leaves 28 points more
  pageable. **Level 4**: a profile pins the hot experts, so what stays pageable
  is the cold tail, selected rarely, whose pages leave RAM between uses;
  address order leaves whole layers pageable, hot experts included, and those
  stay resident. Which experts fault was not identified. **Corrected by
  EXP-0007 (Finding 13):** the faults are first reads since the load (99.9%),
  and an expert once read essentially never faults again (0 to 5 slow re-reads
  per run); the profile's remainder has more
  experts not yet read, not pages that leave RAM between uses.
- **So the offline replay gives the share but not the milliseconds.** The replay
  reproduces every arm's measured pageable share within 0.2 points (0.1 once a
  one-pass offset in its windows was fixed). Converting share to ms with
  EXP-0005's slopes overestimated every gain: by 0.1 to 0.35 ms for three of the
  H1 arms and by 0.5 to 1.5 ms for H2, on128x15k and the story's file profile.
  Two causes: the extra faults above, and passes before the registration slower
  than the rebuild from EXP-0005's timelines assumed.
- **Registration has a cost that can come later.** `cudaHostRegister` on evicted
  pages can return fast (7.66 GiB in 2-3 ms in address order at load), but a
  GPU-idle stream sync of 0.9 to 2.9 s follows every load-time registration
  before the prompt (at most 53 ms in arms that pin nothing at load). Mid-run at
  15000 MiB one token stalls 1.4 to 1.8 s, inside one register call for N = 64
  (1.5-1.6 s) and at the next stream sync for N = 128 (1.2-1.3 s), with 1.3 to
  1.6 million page faults and 1.5 to 2.1 GiB of disk reads. An untraced run
  without eviction or balloon logged 14.57 GiB registered in 164 ms; whether a
  stall followed was not measured. **Level 4**: paging in the non-resident
  registered pages is the leading cause, the balloon's pressure the second; the
  driver mechanism is unknown.
- **Memory.** At the default cap it pins only experts the run uses, so it uses
  less RAM: warm working set 16457-16539 MiB against the file profile's
  17013-17025 and address order's 18289-18295. At 15000 MiB it uses more (warm
  median available 465-774 MiB against 859-1060), because the pageable experts
  it leaves are selected later and stay resident.
- **Upload fragments are cheap.** Expert-level pinning splits neighbouring
  experts' uploads at page edges: 67 to 84 pinned copies under 4 KiB per token
  at the default cap (30 for the story's online profile, 19 to 27 at 15000 MiB;
  7 under address order), about 0.2 ms of DMA and 0.1 ms of idle per token.

**Limits.** One in-domain and one out-of-domain prompt, two reps, one headroom
level. Five of the six runs at 15000 MiB had a warm median below 1 GiB
available, so those comparisons are headroom-limited. The three arms repeated
from EXP-0005 ran 0.7 to 1.4 ms slower here, mostly in slow-copy idle, at 0.2
to 1.7 GiB less launch headroom; the cause was not tested.

---

## Finding 13: the faults left after pinning are first reads, and a probed batch prefetch removes them

**Level 1** (EXP-0007: 2048 MiB cache, 1024-token traced runs, two reps per arm
in mirror order, a balloon targeting 19968 MiB available at launch (19880 to
20028 measured; `prof_r1` 88 MiB short with nothing held), a copy log of every
expert upload joined with the selection trace). Level 4 where
marked.

- **99.9% of the hard faults left are a pageable expert's first read since the
  load.** Of the slow pageable expert uploads (below 1.5 GB/s over the host
  call) 99.9% are of an expert the host had not read since the load, under
  profile and address-order pinning at the default cap and in the first 126
  tokens of an unpinned cold run. An expert the decode has read once is
  essentially never slow again: 0 to 5 per run of 38,600 to 184,000 later
  uploads, none after a gap of 500 passes or more. Copy speeds fall in three
  classes (`prof_r1` medians): re-reads 7.2 GB/s, fast first reads 3.2 GB/s,
  slow first reads 0.38 GB/s. The working-set probe of `LLAMA_MOE_PREFETCH=2`
  finds exactly the first reads outside the working set, call for call; that
  the fast ones come from standby and the slow ones from disk is level 4
  (their per-page cost against gate G's).
- **Whether a first read faults depends on where the expert sits in the file.**
  The file's last 2.1 GiB (from about 18.7 of 20.82 GiB, layers 35-39) never
  stayed resident after the load at about 19.5 GiB available: its prefill
  uploads were already slow, and its first reads stay 82 to 100% slow all run.
  The head is lost in file order: pageable first reads in layers 10-14 go from
  0% slow (tokens 3-50) to 99% (387-1022) under the profile, a front that is
  further on at 1 GiB less headroom, while the layers between the front and the
  tail almost never fault. The front moves with the run's own memory use (its
  working set grew from 12.9 to 17.3 GiB in one run), not with the balloon's
  size (0 or 1344 MiB held gave 3803 and 3746 slow first reads). Pooled, 44 to
  45% of first reads are slow over tokens 3-1022 (34 to 36% over 3-130, 60 to
  71% over 387-1022), but that is an average over layers near 0% and near 100%.
  **Level 4:** Windows repurposes the oldest standby pages first; under the
  profile the head was already gone at the prefill, plausibly displaced by the
  registration of the pinned experts at load.
- **So the warm fault rate is the rate of new first reads in the lost
  regions.** Under the profile, pageable first reads fall from 27 per pass
  (tokens 3-130) to 3.5 (387-1022), of which 2.1 are slow, the same as its slow
  copies per token. The profile faults more per pageable copy than address
  order because more of its pageable uploads are first reads (10.4% against
  4.0%), which explains 103% of the difference over tokens 3-1022; it is not
  that pages leave RAM between uses. This corrects Finding 12's level 4
  explanation and answers Finding 9's open question for these configurations.
- **Level 4, a lever:** the non-expert tensors uploaded to the GPU (2.0 GiB)
  are read through the mapping and stay mapped after the load (level 2, code:
  the loader unmaps only the file outside the span of the CPU-mapped tensors,
  here about 0.5 GiB, and on Windows `unmap_fragment` does nothing), probably
  in the working set: about the size of the tail that never stays resident
  (ROADMAP R21).
- **One `PrefetchVirtualMemory` call per layer over the missed experts' pages
  turns the serial faults into one parallel read** (gate G, cold: 0.24 to 0.32
  of the faulting copy's time for 1 to 8 experts; it blocks until its reads are
  done). Over pages already in RAM it is pure cost: 0.12 to 0.16 us per 4 KiB page
  resident and 0.20 to 0.26 us from standby.
- **Probing the working set first (`LLAMA_MOE_PREFETCH=2`) keeps the gain and
  drops the cost.** `QueryWorkingSetEx` on one page per candidate range leaves
  2.13 of 49.34 MiB per pass to prefetch under the profile. ms per token:

| arm | 387-1022 | 3-1022 | slow-copy idle | no-API idle |
|---|---:|---:|---:|---:|
| profile, no prefetch | 41.77 | 44.38 | 3.51 | 0.72 |
| profile, prefetch all (mode 1) | 40.81 | 41.65 | 0.00 | 2.96 |
| profile, probed (mode 2) | **39.18** | **40.10** | 0.02 | 1.59 |
| address order, no prefetch | 45.16 | 48.32 | 2.81 | 0.77 |
| address order, mode 1 | 47.19 | 48.51 | 0.02 | 5.46 |
| address order, mode 2 | 43.42 | 44.79 | 0.00 | 1.54 |

  Mode 2 is 6.2% faster warm and 9.7% over tokens 3-1022 under the profile
  (3.9% and 7.3% under address order), the same sign in both rounds. Mode 1
  prefetches pages that are already resident and loses warm under address order
  (+2.03 ms). Unpinned and cold (tokens 3-126), mode 1 is 16.5% faster (78.43 to
  65.52 ms) and cuts the fault wait (slow-copy plus no-API idle) to 0.42;
  its fast-copy idle rises by 1.9 to 4.1 ms (prefetched pages are copied from
  standby), so all idle falls to 0.65-0.71.
- **What is left is the blocking read itself**: in mode 2 the prefetch calls
  add 0.87 ms per token of no-API idle warm and 3.1 ms over tokens 3-130.
- **Less launch headroom costs prefill and faults**: 1 GiB less (18944 against
  19968 MiB) took prefill from 2.59-2.74 to 3.22-3.25 s and slow copies from
  3.70 to 5.00 per token over tokens 3-1022, +0.93 ms per token warm. One
  further level only, so no slope.

**Limits.** One prompt, two reps in one session, the 2048 MiB cache at the
default pin cap, two headroom levels 1 GiB apart, Windows only (elsewhere
`llama_prefetch` is `madvise(MADV_WILLNEED)` and the probe is skipped; not
measured). Mode 2 was not run unpinned, at 15000 MiB or at the lower headroom.

---

## Finding 14: above one token's experts upstream's ClassLRU beats the branch's SLRU; below, the sampled victim still wins

**Level 1** (EXP-0008: `LLAMA_MOE_CACHE_POLICY=classlru` on hardware at seven
sizes on the `prompt` trace, exact call for call against
`scripts/moe-cache-tune.py`'s ClassLRU; the other three prompts by replaying
ClassLRU on the shipping run's own trace). Hit-rate points, ClassLRU minus the
shipping SLRU:

| cache MiB | prompt | prompt_b | prompt_c | prompt_d |
|---:|---:|---:|---:|---:|
| 256 | -2.04 | -1.39 | -1.72 | -2.84 |
| 384 | -1.15 | -0.69 | -1.57 | -1.53 |
| 528 | +0.70 | -0.16 | -0.24 | -0.69 |
| 586 | +0.37 | +0.57 | +0.43 | +0.42 |
| 645 | +3.61 | +1.23 | +0.22 | +0.92 |
| 1024 | +4.98 | +2.93 | +2.91 | +2.14 |
| 2048 | +2.02 | +2.16 | +1.78 | +0.38 |

- The sign agrees on all four traces at 256 and 384 MiB (SLRU) and from 586
  MiB up (ClassLRU). The turn is at the SLRU's own crossover (586 MiB is 0.99
  slots per token's experts, sampling on; 645 is 1.09, off).
- So what the branch adds over upstream is the sampled frequency-and-distance
  victim below one token's experts (Findings 3 and 7). Above it the SLRU's
  ramped protected segment loses to upstream's frequency classes, by up to 5
  points (1024 MiB, `prompt`); the shipping SLRU's dip at 645 MiB (31.23%,
  below 586's 32.04%) is part of that.
- Host cost was not measured. R22 is the hybrid.
- **EXP-0009 made the hybrid the default** (ClassLRU from one token's experts
  per group up). Measured group by group on all four prompts, it ties below
  the switch and wins at 645, 1024 and 2048 MiB, but at 610 MiB (the 36-layer
  group at 1.035 tokens' worth of slots, ClassLRU; the 3-layer group SLRU in
  both arms) it loses 0.84 points on `prompt_c` (+2.34, +0.25 and +0.08 on the
  others). At 1.09 tokens' worth (645 MiB) ClassLRU wins on all four (+0.22
  to +3.61). Group by group at 586 MiB (ClassLRU replayed offline on the
  gate's traces, exact): +0.40 to +0.74 points in the 36-layer group at 0.99
  tokens' worth, against the sampled SLRU, and -0.04 to -0.18 in the 3-layer
  group at 0.92. So ClassLRU beats the sampled SLRU just below one token, and
  just above it, where the SLRU no longer samples, the sign at 1.035 depends
  on the prompt. Where the switch is best is not mapped (R23).

## Finding 15: a GPU-side wait is worth only the host's lead over the GPU

**Level 1** (EXP-0008: four 1024-token traces at 2048 MiB, address order,
slot maps pageable against pinned, mirror order; B2 ABBA/BAAB).

- With the 1 KiB slot maps in pinned memory their upload stops waiting (28 us
  to 0.8 us at the median), but the graph after it starts 25 to 34 us later
  instead of 2.6 us, warm wall time does not improve (pinned 45.86 and 44.51
  ms per token, pageable 43.36 and 43.57) and B2 is unchanged (+1.1%, inside
  the spread). Busy time is equal; only idle grows.
- The host calls each layer's graph launch a median 57 us before the GPU
  reaches it with pageable maps, 33 to 38 us with pinned ones, and in the
  slowest tenth of the layers after it. Its time inside `cudaMemcpyAsync`
  grew by 1 to 2 ms per token (Q22).
- So EXP-0007's 1.48 ms per token of slot-map wait was not a saving waiting to
  be taken. Before predicting a gain from removing a gap on the GPU timeline,
  check the host's lead: the API call's time against the GPU event that needs it.

## Finding 16: a read costs the bytes of its batches, and a small append uploads most of the experts

**Level 1** for the counters and the times (EXP-0010: Codey's deploy binary and
arguments, a 65-request agent session, four launches with equal token counts
and read totals within 1.6%). **Level 4** for the share of a batch's time that
is the upload.

- A batch above 32 tokens bypasses the cache and uploads every expert it uses
  that the cache does not hold (Finding 5). On source text and tool results
  that is **7.0 GiB for 81 tokens, about 12 GiB for 300, 14.0 GiB for 1,148 and
  14.4 GiB for a full 2,048**, of 18.32 GiB of experts, with another 2.8 to 2.9
  GiB copied out of the 3,068 MiB cache inside the GPU. So 81 tokens already
  use 58% of all experts and 1,100 use 92%.
- The time follows the bytes: over 54 appends **read s = 0.04 + 0.160 x
  uploaded GiB (r2 0.907)**, against r2 0.749 for tokens. A batch of 65 to 128
  tokens takes 1.35 s, of 257 to 512 tokens 1.94 s, of 2,048 tokens 2.54 s.
- The same batch sizes on a text of 20 distinct words upload 6.3 GiB instead of
  14.4 and take 1.31 s instead of 2.45: 0.14 s per GiB. By that slope about 2.0
  s of a 2.45 s code batch is the upload (level 4, two points).
- **In an agent session reading is 46.5 to 46.8% of the time** at 86 generated
  tokens per request, and half of the reading is appends of one batch: 1.96 s
  and 12.0 GiB each. Reads put 1,223 GiB on the link in 210 s and generation
  1,235 GiB in 239 s (227 MiB per generated token; hit rate 61.89% at 3,072
  MiB).
- What follows: nothing that changes the cache's size or policy changes a
  read, since the cache holds 16% of the experts and a batch needs 58 to 92%.
  A read gets cheaper only with fewer bytes per batch (fewer batches per read,
  experts kept between batches, or the CPU for an expert that few tokens of
  the batch use), a faster byte (a larger pinned share: 42% is registered by
  default), or bytes moved while the GPU computes.
- Not measured: where inside a batch the time goes (no timeline of a read),
  and how the bytes split between pinned and pageable memory.
- **One batch of 4,096 tokens uploads about what one of 2,048 does** (level 1,
  EXP-0011, `-b 4096 -ub 4096`): the 7 long reads of B8 upload 304.3 GiB
  instead of 506.6 (4.35 MiB per token against 8.17), a 4,096-token batch
  takes 3.2 to 3.6 s against 4.9 s for two of 2,048, and file pages of 6,400
  to 7,400 tokens read in 6.3 to 6.8 s instead of 9.4 to 9.9. An append of one
  batch does not change. What it costs is in Finding 18.

## Finding 17: what a server reuses for this model, and what it keeps in RAM

**Level 1** (EXP-0010, the `-lv 4` arm; the rules themselves are level 2, code).

- `--cache-reuse` and context shift are off (IMROPE). **An append reuses the
  whole previous prompt but 4 tokens**: the server restores the checkpoint it
  made 4 tokens before the previous end, in every one of 57 appends.
- Anything that changes the prompt earlier restarts from the newest checkpoint
  at or before the change, and reads everything after it again: a move of
  Codey's history cut (12,837 and 9,652 tokens, 13 to 19 s), a changed end of
  the system text (14,038 tokens, 20 to 21 s), the start of a sub-agent.
- **A checkpoint is 62.813 MiB** (the recurrent state). The limit of 32 was
  never reached: the server thins checkpoints closer than
  `--checkpoint-min-step` (8,192 tokens) to a later one, and that removed the
  one at the start of the first user message at the first file page. The
  oldest stays, here 2,048 tokens before the end of the fixed prompt, so a cut
  move or a sub-agent's start reads about 2,000 tokens of the fixed prompt
  again (about 2.4 s).
- **Switching conversations on the one slot works**: the parent came back
  from the host prompt cache after a sub-agent and after a topic request in 36
  to 46 ms with 4 tokens lost.
- **That cache keeps what cannot be used again.** It saves the slot's state
  (0.6 to 1.06 GiB for 16,000 to 32,000 tokens, checkpoints included) whenever
  the next prompt keeps under half of the old one, so every cut move and
  system change leaves a save behind. One session left 6 prompts and 3,796
  MiB, toward a default limit of 8,192 MiB (`--cache-ram`), and the server's
  private bytes grew from 8.08 to 11.99 GiB.
- On this machine that RAM is the experts' own: with 16.3 GiB available before
  the launch, a session ran at a median of 0.5 to 0.6 GiB available and took
  2.9 to 4.5 GiB of hard faults. Their cost in time was not separated (Q25).
- **`--cache-ram 2048` keeps both restores and drops the rest** (level 1,
  EXP-0011, three launches): 3 prompts and 1,894 MiB at the end instead of 6
  and 3,796, the server's private bytes 1.8 GiB lower, the tokens of every
  request unchanged, no change in time. Available RAM does not rise (+124
  MiB at the median): the experts' pages take what is freed.
- **The oldest checkpoint follows the batch size** (level 2, code; level 1 at
  two sizes): a checkpoint is made `min(n_batch, 4 + n_ubatch)` tokens before
  the end of a prompt, so at `-ub 2048` the oldest is 2,048 tokens before the
  end of the fixed prompt and at `-ub 4096` 4,096 before it (1,612 instead of
  3,660 here). Each restart from it reads 2,048 tokens more.
- **The server's private bytes follow its GPU memory**, not the registered
  experts (level 1, EXP-0011): 8.08 to 8.11 GiB after the first request with
  7,842 or with 10,162 MiB registered, 8.88 to 8.91 GiB with a compute buffer
  512 MiB larger. Why is level 4 (Q26).

## Finding 18: on Codey's server the card is the tight resource, and the desktop takes the margin

**Level 1** (EXP-0011: 20 launches of B8 on Codey's deploy binary, by day, the
user at the machine over Remote Desktop; single launches per setting, three
quiet references within 1.9% for reads and 2.1% for generation). **Level 4**
for why a launch with no free memory collapsed.

- **In Codey's configuration 314 to 327 MiB of the card is free** (the
  server's own query at exit: 6,210 MiB its own, 1,649 to 1,662 MiB other
  programs). By the per-process counters the server has 6,441 MiB committed
  and the other programs 2,381 MiB, 1,540 of it the `dwm` of the Remote
  Desktop session: 8.8 GiB committed on a card of 8.2. It works because only
  about 850 MiB of the others' is in the card while the display is still.
- **512 MiB of expert cache is 4.3 points of hit rate and 6.3 to 7.5% of
  generation time**: 61.84% at 3,072 MiB, 57.56% at 2,560 MiB (1,256 slots a
  layer instead of 1,508), 11.2% more bytes on the cache path.
- **575 MiB of compute buffer (`-ub 4096`) is 23 to 29% of the long reads** and
  10 to 14% of all reading in B8 (Finding 16).
- **The two trade one for one.** `-ub 4096` with the cache at 2,560 MiB: reads
  -10.4%, generation +6.3% per token, the sum -0.9%.
- **With nothing free, the desktop breaks the server.** `-ub 4096` with the
  full cache leaves 0 MiB. With the display still the session is 2.9 to 6.6%
  shorter; in the one launch where the Codey window repainted for ten
  minutes, file pages took 32 to 83 s instead of 6.5 and generation 53 to 98
  ms per token instead of 42. Its undisturbed requests were as fast as the
  quiet launch's.
- **Even with 0.3 GiB free the desktop costs time.** While the Codey window
  repaints (2 to 8% of the 3D engine) a request reads 6 to 30% slower and
  generates 5 to 15% slower (six launches, against the same requests of a
  quiet one).
- What follows: a setting that moves GPU memory between the cache, the batch
  and the KV cache gains nothing on B8, and anything that takes memory from
  the card must be tested with the desktop drawing. GPU memory taken back
  from the other programs would pay twice (Q28).

## Finding 19: of the opt-in wins of single-token decode, only the profile order carries to Codey's server

**Level 1** (EXP-0011, single launches). Findings 11 to 13 were measured at a
2,048 MiB cache in a fresh process that generates 1,024 tokens. Codey's
server has a 3,072 MiB cache, has read every expert many times before it
generates, and starts with other programs holding RAM.

- **`LLAMA_MOE_PIN_PROFILE` with a trace of the same session: generation
  -6.1% per token** (-4.9 to -6.9% against each of three references), reads
  unchanged, nothing lost at the start. In decode the profile order gave
  -8.1% against address order at the same cap (Finding 11). The profile is of
  the session it ran on; Finding 20 has the profiles of other sessions.
- **`LLAMA_MOE_PREFETCH=2`: nothing.** Generation +0.2% against a reference in
  the same machine state and -1.5% against the quiet baseline, inside the
  references' spread. A quiet session has 2.4 to 5.8 GiB of hard-fault input
  for 2,460 GiB uploaded: there is little to prefetch.
- **`LLAMA_MOE_PIN_ONLINE=64`: 1 to 4% of generation** (-4.0%, -1.3%, -2.5%,
  -3.3% in four contrasts; the first run was disturbed), for 5 to 13 s more on
  the first read after a start. It ranks by the first 64 generated tokens
  after the load.
- **`LLAMA_MOE_PIN_MIB=10240`: worse.** Reads +5.0%, generation +4.8% against
  the same launch at the default cap, hard-fault input 15.2 GiB against 4.6.
  The default cap (a quarter of RAM) is at or above what this machine can
  give with its other programs open.

## Finding 20: a pin profile carries from one coding session to another, and its coverage ranks it

**Level 1** (EXP-0012: 13 valid launches of B8 by day, two to three per
setting, references 4.9% apart in generation). `LLAMA_MOE_PIN_PROFILE` pins
the experts most selected in a trace's batches of 8 tokens or fewer, 4,335
of 10,240 at the default cap, in place of whole tensors in address order.

- **Generation per token against the default pinning:** the session's own
  trace -5.6% (-5.9% with a third launch; 4.4 to 7.0 by launch), a trace of
  another coding session -4.4% (-4.8%; 1.4 to 7.6), a trace of three prose
  prompts -1.8% (-1.9%; 0.0 to 3.9). By three other readings of the same
  launches the other session's profile gives 3.8 to 5.2% and prose's 0.2 to
  1.4%. No profile launch was slower than the references by the rule.
- **Nothing else moves:** the same bytes pinned (7,943 MiB against 7,842),
  the same hit rate and uploads, no GPU memory, the load within its spread.
  Reads are unchanged with the two coding profiles (+0.6%, +1.0%). A session
  is about 2% shorter.
- **Coverage** is the share of a session's small-batch selections on experts
  the profile pins: 81.9% (own), 79.3% (other session), 58.9% (the first 64
  batches, as online pinning takes them), 52.9% (prose), and 41.8% of the
  bytes by default. The gains are in that order: 5.9, 4.8, 2.8 (EXP-0011),
  1.9, 0. It is computed from two traces with no launch
  (`EXP-0012/coverage.py`). As a formula, gain in proportion to the coverage
  above the default's, it passes its test by the rule and gives too much for
  the other session in the other readings (0.93 of the own gain predicted,
  0.68 to 0.88 measured): use it to rank.
- **Limits:** both sessions come from one generator with the same fixed
  prompt; a profile of real Codey work is not measured (Q29). Prose's reads
  were 2 to 4% under the references around them in three launches,
  unexplained (Q30).

## Finding 21: the server can keep the pin profile itself, if it saves while it runs

**Level 1** (EXP-0013: B3, a kill test and ten launches of B8 at night,
references 1.1% apart in generation), and level 2 for how Codey stops its
server. `LLAMA_MOE_PIN_COUNTS=<file>` makes the cache count the experts of
every batch of 8 tokens or fewer, write the counts to the file every 1,024
such batches and at teardown, and pin by the file's counts at the next load.

- **The counts are a profile, exact:** after a session the file equals the
  small-batch counts of the session's trace expert by expert (2,488,000
  selections on 10,212 of 10,240 experts), and a load by it registers the
  same bytes in the same ranges as a load by the trace (7,943.26 MiB, 7,407
  ranges). A second session adds to the file exactly.
- **A server that is killed never runs its teardown.** Codey ends its server
  with `taskkill /T /F` (`serverproc.rs`). A server killed that way after
  1,651 small batches left a whole file with the first 1,024, and it loaded
  at the next start. Anything a server writes only at exit is lost under
  Codey; this holds for any later feature that keeps state.
- **The gain is the trace's:** with the counts of another session B8
  generates 4.7% faster per token than the default pinning (-4.2, -4.9,
  -4.9%), with that session's trace as the profile 4.4% (-3.8, -5.1); reads
  -0.3% and +0.4%; reading and generation together 2.6% shorter. EXP-0012
  had 4.4 to 4.8% for the same kind of profile by day.
- **The cost does not show:** a file of 38 KB against a trace of 14 MB, read
  in 3 ms against 140; five saves in a session of 5,631 small batches;
  0.6 to 0.7 s at the load to register 7,407 ranges, as with a trace.
- **Limits:** the counts were of a synthetic session, not of Codey's work;
  counts only grow (no decay); the kill test covers one save interval; one
  launch of the deploy binary was faster than every reference of the new
  build by 0.2 to 0.5%, not settled (Q31).

## Architectural facts

Level 2 unless marked. Detail in ARCHITECTURE.md.

- **Master already has the cache.** Per-device SLRU, host slot map per layer,
  uploads on the scheduler's slot-map copy callback. Generation (ubatch <= 32)
  reads through it; larger ubatches bypass it but may still read out of it.
- **The mixed `UD` quantization splits this model into three cache groups**
  (36 layers at 1.812 MiB per expert, 1 at 2.195, 3 at 1.945). Each group gets
  its own slot budget and its own LRU, so a small total budget can leave a group
  with **zero** slots, which falls back to the bypass path. Level 1: this is why
  the 384 MiB row gains less than its traffic saving.
- **18.32 GiB of the 20.81 GiB model is expert weights.** The experts, not the
  dense weights, are what cannot fit in 8 GiB.
- **`-ngl 99 -ncmoe 40` is the only configuration this model fits in** on 8 GiB:
  all experts in host memory, dense weights and attention on the GPU.
- **Uploads are serialized with compute by construction** (EXP-0004): one
  stream, and two host waits per MoE layer (the scheduler's sync before the
  slot-map input, and the cache's sync after the 32-byte router read-back).
  Overlap needs a second stream and, across layers, prediction.
- **CUDA graphs are used** during generation: 41 graph launches per token. A
  token every 256 re-captures and runs most graphs eagerly.
- **The GPU has one copy engine** (`asyncEngineCount = 1`) and runs under WDDM.
- **llama.cpp prefetches the whole model file at load** (`src/llama-mmap.cpp`,
  about lines 611-627), more than the free RAM here, and **the MoE cache never
  prefetches**: `llama_prefetch` and `llama_prefetch_rows` have no caller there.
- **At 256 and 586 MiB one layer gets no cache slots** and runs its MoE on the
  CPU, which costs about 2 ms per token of GPU idle (level 1). 528 MiB too
  (EXP-0005).
- **With the cache off, decode computes the experts on the CPU** (level 1,
  EXP-0005). They are host weights, and the CUDA backend offloads an op on host
  weights only at a batch of 32 or more (`GGML_OP_OFFLOAD_MIN_BATCH`, default
  32). `GGML_OP_OFFLOAD_MIN_BATCH=1` computes them on the GPU instead, uploading
  the selected experts each token.
- **The copy-edge rule** (level 1, EXP-0005, cudart 12.6): a host-to-device copy
  that starts in a `cudaHostRegister`'d range and runs past its end fails with
  `cudaErrorInvalidValue`, synchronous or async. A copy that starts in pageable
  memory and ends inside or runs through a registered range succeeds. Expert
  tensors start off page boundaries, so pinning single experts needs every
  upload split at the ranges' edges (`llama_moe_cache_set_async`).
- **The CUDA host buffer type caps a buffer at 4 GiB, and a chunk that
  `cudaMallocHost` refuses silently becomes a pageable CPU buffer** (level 1 for
  the effect, level 2 for the code). The failure is logged only at debug level,
  and the multi-buffer keeps the `CUDA_Host` name. `--load-mode none` asks for
  19275 MiB in five chunks; here the fourth (layers 25 to 32) fell back.

## Measurement discipline

Level 1, all learned the hard way. FAILED_APPROACHES.md has the detail.

- **Hit rate and uploaded bytes carry every claim.** Both are exactly
  reproducible for a fixed model, prompt and greedy decode. Throughput is
  corroboration only, and must be reported with its control rows.
- **Never run two benchmark processes at once.** Each maps the whole 20.81 GiB
  model; two exhaust 31 GiB, the run goes disk bound, and every cache size
  returns the same ~6 tok/s, making the cache look inert.
- **Sweeps must be order-balanced.** The second arm inherits a warmer page cache.
  Run in sequence, the frequency policy appeared to gain 4 to 12% even at sizes
  where its hit rate is *lower* by construction.
- **Free host RAM changes the answer.** At ~18 GiB free the control rows span
  +-1.3%; at 16.1 GiB they span +3.7% to -3.9% and absolute throughput is 10 to
  15% lower. Record free RAM with every throughput number.
- **Do not time with `llama-completion -v`.** The per-token debug logging hides
  the effect. Use `llama-bench`.
- **The simulator is trustworthy, and validated on `d854d98b`.**
  `moe-bench/moe_sim.py` matched llama.cpp to the digit on `78a8ae1` (60.82% hit,
  58867.3 vs 58867.26 MiB uploaded, 2044.1 vs 2044.11 MiB VRAM). EXP-0001
  re-validated it on `d854d98b` on **all four traces**, to the integer hit and
  fill counts (prompt: 50092 / 31516 in both). After any rebase run the router
  check (Standing practice) and redo the validation if it fails: the traces are
  base-specific even though the code is not.
- **A short single-process run measures page faults, not steady state.**
  EXP-0004: a cold 128-token CLI generation is 2.1 to 2.5x slower per token than
  tokens 387 to 1022 of the same configuration. Quote warm windows for steady
  state, and say which one.
- **Page-cache state carries over between processes.** A pageable run after a
  pinned run starts partly warm (prefill 3.7 to 7.3 s instead of 13.4 to 13.8 s,
  and up to 60% fewer page faults). Record the prefill time with every timed run
  together with available RAM; it is not a coldness check by itself (EXP-0005:
  cold-evicted pageable runs prefilled in 2.1 to 3.0 s at 19.7 to 21.1 GiB
  available), and order runs by cache state, not only by arm.
- **Evicting the model before launch is not enough** (EXP-0005). `evict.py`
  (memory pressure, no admin rights) makes the launch state reproducibly cold,
  but the load's prefetch then refills the cache as far as available RAM allows,
  and RAM drifted 1.5 GiB through one session, plausibly (not measured) as the
  evictions trimmed other processes. Reps differed by up to 3.9% warm and 28%
  in tokens 3-130, and r1 was slower than r2 in every arm. Hold headroom fixed
  too, and record available RAM before every run.
- **With a fixed launch headroom and a discarded warm-up run, reps agreed**
  (EXP-0006). A balloon held 19968 MiB available at every launch: warm reps
  within 0.8% (0.32 ms), and the slope of r1 - r2 against the rep gap fell from
  0.13 to +0.011 ms per position (95% CI -0.036 to +0.058; a drift half
  EXP-0005's size is not excluded). The arm set and order changed too and there
  was no control, so neither the headroom nor the harness is shown to be the
  cause. Check every guard the plan names: EXP-0006's warm-up went below the 300
  MiB floor for about 5 s and the script checked only for a kill.
- **Pageable share does not convert to milliseconds at one rate across pinning
  orders** (EXP-0006, Finding 12). A profile's pageable remainder faults more
  per byte (2.0 to 12% of its pageable copies against 0.9% under address order;
  EXP-0007: because more of it is not yet read since the load), so a slope taken from one session's
  address-against-profile gap (EXP-0005: 0.125 and 0.163 ms per point) does not
  transfer to other profiles or prompts; in EXP-0006 it overestimated every
  gain.
- **Set every variable the code reads in every harness, or unset it**
  (EXP-0007). `GGML_CUDA_REGISTER_HOST=1` sits in this host's user environment
  (ENVIRONMENT.md), so every process with the MoE cache on that did not set it
  pinned the default cap in address order: B3's "unpinned" cache-on rows, and
  most likely the B2 llama-bench scripts (their environments were not
  recorded). Record the environment of every run (`runs.sh` writes it to
  `info.txt`).
- **A blocking prefetch moves fault time, it does not only remove it.**
  `PrefetchVirtualMemory` returns when its reads are done, so the disk wait
  moves from the copies (slow-copy idle) into GPU idle with no CUDA call
  running. Count both as the fault wait: slow-copy idle alone falls to 0.1-0.3%
  by construction, the sum to 42% (EXP-0007, cold unpinned).
- **Align replay tokens to timeline tokens before scoring windows.** In a
  `LLAMA_MOE_CACHE_TRACE` file, replay token 0 is the prompt's last-layer call
  and replay token t is decode pass t, which is timeline token t. EXP-0006's
  first coverage script was one pass early.
- **ABBA cancels a linear drift, not a memory-state effect** that decays with
  token index. Report the per-round pair differences next to the means.
- **System-wide paging and disk counters are not llama-only** after an eviction:
  trimmed processes page back in during the run (0.10 to 0.65 GiB of reads in
  tokens 387-1022 of a run with no file-backed experts).
- **typeperf stalls for up to 5.5 s while a model loads.** Integrate each rate
  over its real interval; summing rows as 1 s each undercounted disk reads 1.8
  to 4.3x.
- **Bytes over token time is not a link rate.** It folds compute, faults, staging
  and syncs into one number; Finding 4 read it as a link rate for three
  iterations. Measure copies on a timeline instead.
- **Tracing with Nsight Systems costs +0.6 to +2.2% per token** in the 128-token
  runs (unmeasured in the warm regime), host-side, so it lands in GPU idle and
  leaves compute and DMA unaffected (EXP-0004).
- **llama-bench's tg reps are not exchangeable** (2026-11-01 merge check). At
  2048 MiB, fresh process, `-p 0 -n 64 -r 4`, every one of eight runs on two
  builds stepped up the same way: rep 1 7.3 to 10.1 tok/s, reps 2 and 3 14.2
  to 16.7, rep 4 20.6 to 21.0. `std::rand` is never seeded, so rep k decodes
  the same tokens in every process. A `-r 4` mean therefore mixes reps up to
  2.8x apart, for a reason not yet known (Q20), and depends on what ran
  earlier in the process: 24.7 to 27.3 tok/s with pp512 first, which also
  moves the rand stream, so the tokens differ too. Compare builds rep for rep,
  keep the process history identical between arms, and keep the per-rep
  samples (`-oe jsonl`).
- **Check the GPU for other users before timing, not only the process list.**
  A game started between the game check and the timed runs of the merge check.
  pp512-then-tg64 runs at 2048 MiB gave tg64 7.2 to 8.6 tok/s with it
  (`check.sh`, `-r 3`) against 24.7 to 27.3 without it (`bench_r2.sh`, `-r 4`),
  and nothing in llama's output showed why; `nvidia-smi` showed 41% load and
  121 W with no llama process running. The rep count also differs, which
  changes the rep mix and the tokens decoded, so the game's own share of the
  gap was not measured. Log the GPU's load and power before
  every timed arm (`bench_r2.sh` and `bench_r3.sh` do).
- **The B2 reference and a traced CLI run disagree at 2048 MiB**: the traced CLI
  is 10 to 36% slower per token (they agree at 586). Unexplained; do not mix the
  two without reconciling them.
- **Time a read on the kind of text the user reads.** Level 1, EXP-0010. A
  prompt of 15,000 words drawn from a list of 20 reads at 1,421 to 1,444 tok/s
  and source code at 770 to 825 in the same launch, because it uploads 0.43
  times the bytes. Codey's speed check uses such a list, so its read rate says
  nothing about a change in reads of code, and a build looked 1.8 times faster
  than an earlier sweep on source text when it was not.
- **Judge anything for Codey on B8, on a server.** Level 1, EXP-0010. Every
  earlier number here is a fresh process, single-token decode, a 2048 MiB
  cache and a short prose prompt. Codey's server has a 3072 MiB cache, reads
  in 2,048-token batches and spends half of a session reading.
- **By day, run B8's references beside the arms and log the desktop.** Level
  1, EXP-0011. The first reference of the day was 8.2% (read) and 10.0%
  (generation) slower than three later ones because the Codey window was
  repainting; judged against it every arm looked better. Take the baseline
  from launches the other GPU users stayed out of, repeat it until two agree,
  and compare a disturbed arm on its undisturbed requests only (`EXP-0011/
  compare.py` does both). Quiet references by day differ by 1.9% and 2.1%,
  so one launch cannot show a 3% effect.
- **By day the references can be 5% apart with no window drawing; set a
  tolerance wider than that or run more launches.** Level 1, EXP-0012. Three
  references differed by 4.9% (generation) and 7.6% (reading) while the
  Codey window stayed off the GPU: the first four launches had 6.5 to 13.8
  GiB of hard faults, the later ones 1.6 to 3.5, cause not found. Two
  references twelve minutes apart agreed within 0.05%. A rule that needed
  1.5 points passed and could not have been trusted to fail. Mirror the
  order around the middle reference, log the processes' memory beside every
  launch (`EXP-0012/run.sh` does), and use four references or more.
- **At night four references agree within 1.1%; measure small effects
  then.** Level 1, EXP-0013. Four references of B8 between 22:11 and 23:27
  differed by 1.1% (generation) and 1.9% (reading), with 0.8 to 4.7 GiB of
  hard faults a launch, against 4.9%, 7.6% and 1.6 to 13.8 GiB by day
  (EXP-0012). Three launches of one setting were within 0.7 points.
- **Do not judge one launch by "inside the range of the references".** Level
  1 and arithmetic, EXP-0013. With n references and equal builds, one more
  launch falls outside their range 2 times in n + 1. H6 failed that way by
  0.2% and settled nothing. Compare means over several launches with a
  stated tolerance.
- **The server's log at `-lv 4` has no debug line of the llama library.**
  Level 1, EXP-0013: 0 of about 3,500 lines; the information lines are
  there. A check that needs to see an event of the cache in a server log
  must log it as information, or read a file the code writes (the trace).
- **Test the way the application stops the server.** Level 1 and 2,
  EXP-0013. B8's replay stops its server with Ctrl+Break, which runs the
  teardown; Codey kills it. A feature that writes at exit passes B8 and does
  nothing under Codey. `EXP-0013/run.sh kill2` kills a server mid-session.
- **Test a setting that takes GPU memory with the desktop drawing.** Level 1,
  EXP-0011. `-ub 4096` passed a quiet launch 6.6% ahead and took 73% longer
  when a window repainted.
- **Compare policies paired per trace, and require the sign to agree on all four
  traces.** Level 1, from EXP-0001. The spread of one policy **between** traces
  is 4.2 to 7.3 points, which is larger than several of the differences being
  compared, so a positive mean is not evidence. Full LFU at 256 and 384 MiB
  would pass a mean test while three of four traces disagree with it.

## Standing practice: check the router after every rebase

**Level 1.** A base change can perturb the router's top-8, which changes the
generated text and therefore invalidates the traces - EXP-0001 spent a whole
iteration establishing that after the `78a8ae1` to `d854d98b` move.

There is a one-run check. **Run B1 at 2048 MiB with
`LLAMA_MOE_CACHE_POLICY=slru` and compare against `60.25% / 59733.91 MiB`**
(since `10c477876`; `61.38% / 58033.62 MiB` before). Nothing samples at that
size, so the figure is fully deterministic; if it reproduces, the traces are
still valid. The hybrid default (EXP-0009) gives `62.27% / 56705.45 MiB` there,
ClassLRU in every group, which is as deterministic.

Done after the move to `a4699400e` (33 upstream commits, EXP-0003): **exact at
both 1024 and 2048 MiB**, so that base did *not* move the router and no
re-collection was needed. Two bases have now been checked this way, with
opposite answers, which is why the check is worth its one run.

Done twice more, exact both times. After `5df437a57` (upstream `63b4b303b`,
EXP-0004), a weak test: that merge changed no source this build compiles.
After `2ca33f0d7` (upstream `a91eab67d`, 120 commits, 2026-10-31,
`research/results/baseline/rebase-2ca33f0d7/`), a stronger one: the merge
changed CUDA source this build compiles, among it #31188 (MUL_MAT_ID gate/up
and GLU fused in MMQ, the large-batch path; not checked to fire for this
model). There, all eight B1 rows matched the reference to the integer hit and
miss counts: the shipping policy at 256 to 2048 MiB against EXP-0003, LRU at
528 and 2048 against EXP-0002's `sample0` arm. B3 passed 11 of 11 with all 12
outputs byte-identical to EXP-0006's pre-merge ones. The buffer sizes did not
change. test-backend-ops passed 931 of 931 plain MUL_MAT_ID cases;
`-o MUL_MAT_ID` matches that op name only, so #31188's fused cases, named
MUL_MAT_VEC_FUSION, were run separately afterwards: 1376 of 1376, both new
cases included (`test_backend_ops_mmvf.txt`). So that base did not move the
router on the `prompt` trace either. Decode at 2048 MiB showed no change above
about 1% at reps 2 to 4, after run 1 was dropped post hoc (3 against 4 runs;
BENCHMARKS.md B2, "Across the merge"). The first timing attempt ran while a
game used the GPU; it is kept but marked invalid (`NOTE_game.txt`).

**Failed after `10c477876`** (upstream `cddaa915a`, 2026-11-25,
`research/results/baseline/rebase-10c477876/`): `60.25% / 59733.91 MiB`
(49165 / 32443) against `61.38%`, at both arms, which agree with each other
to the count. The B3 outputs differ from EXP-0007's from byte 535 on, cache-off
included, so the router moved: 7530 of the 10201 lookups select a different
set, the first at call 10, layer 8. Which upstream commit moved it was not
looked for. The port of the policy through the merge, which rewrote the cache's
plan step, was ruled out: the simulator reproduces the new counts exactly
from the new trace and the old counts from the old one. As the practice says,
the traces were re-collected (all four) and the simulator re-validated, exact
on each. B1 was re-recorded at seven sizes; the branch's gain below the
crossover is unchanged in size (+10.3 points at 586 MiB, +28.6 at 528).
Earlier simulated tables were computed on the old traces; their conclusions
were not re-checked on the new ones.

**Passed after the merge of upstream `08cd108a1`** (222 commits, 2026-12-02,
`research/results/baseline/rebase-08cd108a1/`): all 14 B1 rows, both arms at
seven sizes, identical to the `cddaa915a` references to the integer counts, and
B3's 15 outputs byte-identical to the `10c477876` check's. So the four traces
re-collected at `10c477876` stay valid. This merge brought quant scales into
the cache (#28898, none for this model) and async host input copies in the
scheduler (#30685, which skip host weights).

**Passed after the merge of upstream `0da2b846c`** (379 commits, 2026-12-14,
`research/results/baseline/rebase-0da2b846c/`): all 14 B1 rows identical to
the integer counts, and the 2048 MiB selection trace equal on both builds at
all 10201 lookups, so the router did not move and the four traces stay valid.
B3 17 of 17. The merge brought three things that overlap this branch, each
kept off or opt-in here. Upstream's lookup inside the graph (ClassLRU on the
device, ade310008) is compiled but never runs; the fork plans on the host.
Upstream's direct-I/O reader for misses (2ed8d0971 and follow-ups) runs only
with `LLAMA_MOE_CACHE_DIRECT_IO=1` and never for a range with a pinned byte.
Upstream's default pinning on Windows (`moe_cache_pins`, 90a6562cd) is never
built, because the fork's `pin_host_experts` must be the only code that
registers host memory: its table decides which uploads split at pinned edges.
Upstream also made the backend's `GGML_CUDA_REGISTER_HOST` default to 1 on
Windows, so harnesses now set it explicitly in every arm. Since EXP-0008 the
cache logs every such variable at load (`impl: env ...`), and
`moe-bench/env.sh` clears them for the harnesses that source it.

## Resolved: the simulated tables hold on `d854d98b`, and on every base through `a91eab67d` for the `prompt` trace (the router check; the other three traces assumed); `cddaa915a` moved the router again (see above)

**Level 1.** EXP-0001 settled this. Upstream's own commits between `78a8ae1` and
`d854d98b` changed the router's top-8 at some positions: with
`--moe-cache-mib 0`, where the cache is never constructed, the two bases generate
different text from the same greedy decode. Consistent with `c49edf096` (fused
FFN gate/up matmuls and GLU in MMQ) and `a55c16e4e` (fused MRoPE and set-rows)
changing reduction order and therefore rounding, but intermediate commits were
not built, so the attribution is **level 4**.

The four traces were re-collected on `d854d98b` and the simulator re-validated.
**Every simulated figure in this document reproduces within +0.45 points**, every
delta in the same direction, and no policy ranking changed. Traffic reductions
reproduce within 0.4 points. The crossover did not move.

Simulator agreement is now established more strongly than before: at 2048 MiB,
where the branch is inert and the policy fully deterministic, the simulator
reproduces llama.cpp's **integer hit and fill counts** on all four traces
(prompt: 50092 / 31516 in both), not merely the ratios.

Note that an expert-selection change does not move uploaded bytes at a 0% hit
rate - every selected expert is uploaded, 8 per layer per token, and expert size
depends on the layer not on which expert. That is why the 384 MiB upstream row is
identical to the last digit across the two bases.

## Correctness invariant

**Level 1. Rewritten by EXP-0005.** The cache only moves expert weights into
VRAM, so **with every expert computed on the same device**, generation must be
bit-identical. `moe-bench/check-correctness.sh` greedily decodes 256 tokens
under every configuration with `GGML_OP_OFFLOAD_MIN_BATCH=1`, so that every
expert is computed on the GPU, and diffs. On `5df437a57` plus EXP-0005, all ten
configurations agree byte for byte:
- the cache off;
- every eviction policy at 528 and 2048 MiB, and 256 MiB;
- whole-tensor pinning, and profile pinning at the default cap.

The reference also equals what the default 2048 MiB cache generates. Any
experiment that changes this output is a bug, not a trade-off.

**What the earlier statement got wrong.** It compared every configuration with
the cache off at 64 tokens. With the cache off (and in a cache group with no
slots) decode runs the experts on the CPU, whose rounding differs from CUDA's.
At 256 tokens the cache-off text diverges from every cache configuration a few
tokens after token 64 (byte 535, where 64 tokens end at byte 524), and 528 MiB
diverges from 2048 MiB at about token 110. So "byte-identical with the cache
off" held only for short outputs. Comparisons between policies at one cache size
are unaffected, because they compute the same layers on the same device. But
hardware rows at 256 to 586 MiB decode a different text than 2048 MiB after
about 100 tokens, so their hit rates are not over the same routing
(OPEN_QUESTIONS.md Q15).
