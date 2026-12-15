ClassLRU minus SLRU (shipping), hit rate points, ubatch <= 8; prompt from B1 on hardware (both policies),
prompt_b/c/d: SLRU on hardware, ClassLRU replayed on the same run's trace (exact on hardware, gate.sh)

| cache MiB | prompt | prompt_b | prompt_c | prompt_d | sign |
|---:|---:|---:|---:|---:|---|
| 256 | -2.04 | -1.39 | -1.72 | -2.84 | SLRU 4/4 |
| 384 | -1.15 | -0.69 | -1.57 | -1.53 | SLRU 4/4 |
| 528 | +0.70 | -0.16 | -0.24 | -0.69 | mixed (SLRU 3/4) |
| 586 | +0.37 | +0.57 | +0.43 | +0.42 | ClassLRU 4/4 |
| 645 | +3.61 | +1.23 | +0.22 | +0.92 | ClassLRU 4/4 |
| 1024 | +4.98 | +2.93 | +2.91 | +2.14 | ClassLRU 4/4 |
| 2048 | +2.02 | +2.16 | +1.78 | +0.38 | ClassLRU 4/4 |

lookups counted equal for both policies in every cell
