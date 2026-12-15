# Merge review, upstream 0da2b846c

Review of the merge of upstream 0da2b846c into the fork (from 0f2b8b12a), run on the uncommitted merged
tree before the check. A workflow of four read-only reviewers, one per area where upstream's 379 commits
meet the fork's changes, each against both parents; every finding went to a skeptic told to refute it.
The reviewers' full accounts stayed in the session's local workflow log; this is the outcome.

## fork-paths

The paths the harnesses run (SLRU planning, the copy log and traces, pinning, prefetch, the large-batch
upload, the slot-map copy) are intact and reached the same way as before the merge. No defects.

## dead-in-graph

Upstream's lookup within the graph (ade310008) is kept verbatim but off: `in_graph` is a constant false,
LLAMA_MOE_CACHE_IN_GRAPH only warns, and the device-side `upload()`/`download()` stubs sit behind early
returns. No path reaches ClassLRU or the device fill ops. No defects.

## context-header

`sched_copy_experts` keeps one guard with `copy_all = ggml_backend_sched_get_n_copies(...) > 1`, tries
`upload_experts` (upstream's reader) first and falls back to the fork's `upload()`. The header exports
both. No defects.

## pin-dio-prefetch

One minor finding, confirmed and fixed before the check: the copy log missed the large-batch uploads that
`upload_experts` queues for the reader. They are now logged as call 0 with a time of 0 (the reader batch
is not timed).

One finding kept as designed, not a defect: with LLAMA_MOE_CACHE_DIRECT_IO=1 next to LLAMA_MOE_PIN_PROFILE
or LLAMA_MOE_PIN_ONLINE, pinned ranges are page-rounded, so they reach into neighbouring unpinned experts
and about two thirds of the unpinned misses skip the reader. A slot fill whose host range holds any pinned byte goes through
`llama_moe_cache_set_async` instead of the reader, and B3 shows both rows byte-identical to cache-off.
