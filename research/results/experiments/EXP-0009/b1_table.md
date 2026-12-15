Hybrid (default) on hardware against the SLRU in every group (the default before EXP-0009), hit rate points, ubatch <= 8.
prompt: both arms in this gate; prompt_b/c/d: SLRU from EXP-0008 policy4.csv (hardware, same selections), 610 MiB from this gate.

| cache MiB | prompt | prompt_b | prompt_c | prompt_d |
|---:|---:|---:|---:|---:|
| 256 | 16.92 (+0.00) | 20.82 (+0.00) | 20.66 (+0.00) | 19.22 (+0.00) |
| 384 | 23.76 (+0.00) | 28.24 (+0.00) | 28.67 (+0.00) | 25.96 (+0.00) |
| 528 | 29.67 (+0.00) | 34.22 (+0.00) | 34.81 (+0.00) | 31.40 (+0.00) |
| 586 | 32.04 (+0.00) | 35.99 (+0.00) | 36.44 (+0.00) | 33.03 (+0.00) |
| 610 | 33.32 (+2.34) | 37.95 (+0.25) | 38.18 (-0.84) | 34.70 (+0.08) |
| 645 | 34.84 (+3.61) | 39.20 (+1.23) | 39.61 (+0.22) | 35.87 (+0.92) |
| 1024 | 46.04 (+4.98) | 49.50 (+2.93) | 51.59 (+2.91) | 46.44 (+2.14) |
| 2048 | 62.27 (+2.02) | 63.58 (+2.16) | 67.04 (+1.78) | 61.82 (+0.38) |

prompt, uploaded MiB: hybrid against slru
| cache MiB | hybrid hits / misses | hybrid uploaded | slru uploaded | change |
|---:|---:|---:|---:|---:|
| 256 | 13461 / 66107 | 120607.58 | 120607.58 | +0.00% |
| 384 | 18907 / 60661 | 110632.98 | 110632.98 | +0.00% |
| 528 | 23609 / 55959 | 102034.90 | 102034.90 | +0.00% |
| 586 | 25497 / 54071 | 98591.91 | 98591.91 | +0.00% |
| 610 | 26509 / 53059 | 96753.55 | 100115.73 | -3.36% |
| 645 | 27721 / 51847 | 94541.39 | 99745.74 | -5.22% |
| 1024 | 37573 / 44035 | 80940.91 | 88328.32 | -8.36% |
| 2048 | 50820 / 30788 | 56705.45 | 59733.91 | -5.07% |

256 hybrid == slru: True
384 hybrid == slru: True
528 hybrid == slru: True
586 hybrid == slru: True
610 hybrid 33.32 slru 30.98 classlru 33.33
645 hybrid == EXP-0008 classlru: True
1024 hybrid == EXP-0008 classlru: True
2048 hybrid == EXP-0008 classlru: True
prompt_b 610: hybrid 37.95 slru 37.70
prompt_c 610: hybrid 38.18 slru 39.02
prompt_d 610: hybrid 34.70 slru 34.62
