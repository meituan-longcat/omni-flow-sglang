# External resource integration on SGLang v1.0.0

The upstream baseline is `v1.0.0` (`168f85b3a17284a4507124ba843c50d646936222`).
Review the complete tree delta against that tag when upgrading; the internal
master already contains migration changes and is not the upstream baseline.

SGLang owns scheduling, compute and its numerical buffer views. The selected
external adapter owns storage registration, IO, publication, cancellation and
physical completion. Integration modules must not create a second allocator,
cache lifetime authority or framework executor.

External KV adapters implement `finalize_model_pools(runner)`. SGLang invokes
this startup hook after target/auxiliary pool allocation and before graph
construction. The adapter validates its auxiliary dependencies, seals its
original resource owner and installs private padding; successful repeated calls
must be harmless. SGLang does not inspect the adapter's private pool registry.
Deploy this contract together with the corresponding adapter implementation;
a missing hook fails startup rather than falling back to framework-specific code.

## Boundaries to preserve

| Boundary | Integration modules | Contract |
| --- | --- | --- |
| Optional model loading | `model_loading` | Native loader construction and postprocessing remain intact. Only an explicitly selected RequestCache supplies shared loading; adapter errors propagate. Ordinary loading does not import Omni Flow. |
| Request admission and completion | `runtime_hooks`, `engine_lifecycle`, `request_bridge`, `request_runtime`, `rpc` | `SchedulerRuntimeHooks` and `engine_lifecycle` centralize scheduler/engine hooks, IPC/RPC scoping, and owned-process teardown so core SGLang modules remain thin. Bind once at startup; preserve the actual async endpoint, native owner and final physical acknowledgement. Acceptance is not completion. |
| Prefill/group scheduling | `prefill_ranges`, `direct_decode`, `request_groups`, `group_scheduler`, `group_dp_affinity` | Atomic attention ranges, checkpoint stride, single-token cached-prefix direct decode admission (`direct_decode`), group membership, and composable `GroupDPRouter` constrain admission/preemption/retraction without inheriting mixins into core controllers or duplicating resource ownership. Rejected/preempted rows leave through one completion-aware path. |
| Pool geometry and capacity | `external_pool`, `external_prefix_cache`, `kv_capacity`, `state_layout` | Emit readonly `TokenPoolGeometry` / `CapacityProfile` DTOs and delegate pool mapping, capacity negotiation, and prefix-cache construction (`create_external_prefix_cache`) to the configured external adapter. |
| Forward metadata and outputs | `metadata`, `batch_views`, `auxiliary_outputs` | Preserve forward-time request order, position, accepted output length and buffer ownership, including overlapping PP microbatches. |
| Rust ring transport ABI | `rust/sglang-server/src/ring_sender_abi.rs` | Export self-contained versioned `sglang.ring_sender.v1` C-ABI capsules with zero Cargo dependency on external frameworks. |
| Speculative state | `request_runtime` | Capture the accepted endpoint after state/KV commits, before scratch reuse; draft lookahead and namespaces are explicit content semantics (accepted-state forward builder lives in OmniFlow). |
| Attention input semantics | Out-of-tree `AttentionBackend` (`supports_external_extend_mask`) | External frameworks register custom/compact mask attention backends via `register_attention_backend`; SGLang core keeps only the capability flag and hybrid delegation. |

Scheduler entrypoints should contain calls to these boundaries, not copies of
adapter logic. CPU/GPU execution remains synchronous within SGLang; native IO
joins release the GIL. The external framework's async interface owns request IO
and cancellation, with physical drain before recycling scheduler rows or grants.

## Parallel and lifecycle rules

TP and CP cooperate on one request; attention-DP replicas do not share request
agreement. Pipeline stages own distinct components. Stage-local RPC requires an
explicit adapter and complete participant coverage; ordinary collective RPC is
not silently repurposed for PP. The PP request/output transport does not carry external publication plans or
per-stage resource receipts. Publication belongs to the external master; adapters
must establish their write-completion contract independently of the PP ring.

Prefix matching returns logical coverage. Physical indices are projected only
at the read/write boundary. Unfinished checkpoints publish asynchronously;
terminal completion retains the request row until the original native owner
confirms drain. Missing replicas can cause a safe miss, never fabricated state.

The forward failure boundary includes adapter preparation, model execution and
post-forward state capture/publication. Input-stream retention and native failure
completion are independent obligations: an exception in retention must still
attempt completion through the original owner. Failure to record a fence remains
an error; this boundary never manufactures a successful completion receipt.

The Omni Flow adapter closes in this order: stop new admission, drain compute,
await every stage's native resource close, await RPC transport close, then join
owned processes. Failed fences retain their owners. Some PP scheduler processes
still require owned reaping after the grace period; this is not a graceful exit
claim. Startup failure and partial-process cleanup use the same ownership ledger.

## Validation and limits

Tests belong to both repositories: SGLang tests exercise native scheduler/kernel
contracts; Omni Flow tests exercise the selected adapter and actual MM ownership.
Standalone scheduler/loader imports are checked with Omni Flow imports forbidden.
Real TP2/PP2 graph tests and two-host PD state/cancellation probes supplement
unit tests; none substitutes for dataset/model qualification.

The corresponding Omni Flow review record lists exact source snapshots, native
library hashes and model results. Current DeepSeek/Qwen3 Omni quality and
cancellation evidence does not certify every model, quantization recipe, device
backend, hybrid state layout or all topology combinations. In particular,
single-role multi-host/multi-MM and remaining numerical failures stay explicitly
unqualified. Keep historical failures visible when selecting a smaller CI matrix.

Forward precision differences are not repaired by lowering thresholds or adding
model-specific arithmetic paths. Physical layout/ownership repairs (for example
ragged DCP prefix coordinates, empty-shard reductions and private graph padding)
need focused correctness tests. Model checkpoint semantics must remain separate
from optional performance tuning.
