started 2026-12-15T06:07:31Z, build 2026-12-14 22:10:43.369163200 -0700, GGML_CUDA_REGISTER_HOST=1
== 1 hybrid (LLAMA_MOE_CACHE_NONE=1) avail 19614 MiB, gpu idle: 25 %, 33.01 W, 3037 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         12.54 ± 1.47 |

build: 4b5f15c6a (13359)
== 2 hybrid (LLAMA_MOE_CACHE_NONE=1) avail 19506 MiB, gpu idle: 26 %, 34.84 W, 2949 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         10.90 ± 2.71 |

build: 4b5f15c6a (13359)
== 3 slru (LLAMA_MOE_CACHE_POLICY=slru) avail 19588 MiB, gpu idle: 25 %, 33.74 W, 2961 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         11.62 ± 4.14 |

build: 4b5f15c6a (13359)
== 4 slru (LLAMA_MOE_CACHE_POLICY=slru) avail 19600 MiB, gpu idle: 26 %, 33.17 W, 2951 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         10.13 ± 2.86 |

build: 4b5f15c6a (13359)
== 5 hybrid (LLAMA_MOE_CACHE_NONE=1) avail 19416 MiB, gpu idle: 26 %, 33.14 W, 3025 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         11.73 ± 4.50 |

build: 4b5f15c6a (13359)
== 6 slru (LLAMA_MOE_CACHE_POLICY=slru) avail 19497 MiB, gpu idle: 25 %, 33.04 W, 3032 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         11.57 ± 3.98 |

build: 4b5f15c6a (13359)
== 7 hybrid (LLAMA_MOE_CACHE_NONE=1) avail 19360 MiB, gpu idle: 24 %, 32.99 W, 2951 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         12.20 ± 4.46 |

build: 4b5f15c6a (13359)
== 8 hybrid (LLAMA_MOE_CACHE_NONE=1) avail 19220 MiB, gpu idle: 26 %, 33.48 W, 3034 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         12.31 ± 4.55 |

build: 4b5f15c6a (13359)
== 9 slru (LLAMA_MOE_CACHE_POLICY=slru) avail 19153 MiB, gpu idle: 26 %, 33.25 W, 2949 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |         mcmoe |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------------: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |          2048 |            tg64 |         12.14 ± 4.50 |

build: 4b5f15c6a (13359)
part 1 finished 2026-12-15T06:12:57Z, gpu idle: 23 %, 47.86 W, 2959 MiB
finished 2026-12-15T06:39:19Z, gpu idle: 18 %, 41.34 W, 2973 MiB
