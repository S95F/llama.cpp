# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. This is used without a CPU share and not with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

Fork note: this branch does not look up the cache within the graph. The host plans every ubatch and `LLAMA_MOE_CACHE_IN_GRAPH` is ignored (with a warning if it is set to a nonzero value). A group of layers with slots for at least the experts of one token evicts with upstream's ClassLRU, planned on the host; a smaller group evicts with this branch's SLRU (`moe_cache_slru`), whose victim is the least used of 32 sampled slots, weighted by the distance to its layer's next use. In EXP-0008 (four prompts, one model) the sampled victim had more hits at 0.4 and 0.6 tokens' worth of slots, ClassLRU from about one token's worth up.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

Fork note: this branch does not use the default pinning above. The cache pins host experts only with `GGML_CUDA_REGISTER_HOST=1` (unset or `0` keeps them pageable), with its own byte-range table: up to a quarter of the RAM or `LLAMA_MOE_PIN_MIB` MiB (`<= 0` pins nothing), whole tensors in address order, or the experts most selected in a `LLAMA_MOE_CACHE_TRACE` CSV trace (`LLAMA_MOE_PIN_PROFILE=<file>`), by the small batches of earlier runs (`LLAMA_MOE_PIN_COUNTS=<file>`) or by the first N small batches (`LLAMA_MOE_PIN_ONLINE=N`). The cache itself writes the `LLAMA_MOE_PIN_COUNTS` file, every 1024 small batches and at exit, and adds to the counts it read at load. A file that does not match the model is replaced, so set the variable for one server and not for the whole user account. Uploads from host memory are split at the edges of the pinned ranges.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

Fork note: on this branch direct I/O is off unless `LLAMA_MOE_CACHE_DIRECT_IO=1`; the log says when the rule above would turn it on. It never reads bytes in pinned ranges: runs with a pinned byte upload by DMA from RAM. The prefetch (`LLAMA_MOE_PREFETCH`) is skipped while direct I/O is on.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

Fork note: the script simulates upstream's ClassLRU eviction in every group, also in the groups below one token's experts that this branch evicts with its SLRU, and it writes its trace with `LLAMA_MOE_CACHE_TRACE_BIN`.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Fork variables

Environment variables of this branch, for measurement:

| Variable | |
|---|---|
| `LLAMA_MOE_CACHE_POLICY=slru` or `classlru` | evicts with one policy in every group instead of choosing by the slots of the group (`hybrid`, the default); the three variables below apply only to the groups that evict with the SLRU |
| `LLAMA_MOE_CACHE_SAMPLE=N` | number of slots sampled for the eviction victim, `0` restores plain LRU eviction (by default 32 below one token's experts, 0 above) |
| `LLAMA_MOE_CACHE_DIST=0` | scores the victim by use count only, without the distance to its next use |
| `LLAMA_MOE_CACHE_SLRU_RAMP=0` | restores the fixed 50/50 split of the protected and probation segments |
| `LLAMA_MOE_CACHE_LOG=N` | logs the cache stats every N slot-map copies |
| `LLAMA_MOE_CACHE_TRACE=<file>` | CSV trace of each slot lookup (`call,layer,n_ids,n_hit,n_miss,ids`) |
| `LLAMA_MOE_CACHE_TRACE_BIN=<file>` | binary trace of the selected experts, in the format of `scripts/moe-cache-tune.py` |
| `LLAMA_MOE_COPY_LOG=<file>` | CSV log of every cache fill and large-batch upload, with its pinned bytes and host time |
| `LLAMA_MOE_PREFETCH=1` or `2` | prefetches the pages of the misses before their uploads, `2` only the pages that are not resident (Windows) |
| `LLAMA_MOE_PIN_MIB`, `LLAMA_MOE_PIN_PROFILE`, `LLAMA_MOE_PIN_COUNTS`, `LLAMA_MOE_PIN_ONLINE` | pinning, with `GGML_CUDA_REGISTER_HOST=1` (see above) |

At load the cache logs the policy of each group and the value of each of these variables (`env ...`, `-` if not set), so that a log records the configuration that ran. `moe-bench/env.sh` clears them; `check-correctness.sh` sources it.
