# Method Composition

One narrative walk of a cooperative Lennard-Jones cluster run, naming each mechanism from [catalog.org](catalog.md) as it appears. The walk follows `examples/lj_cluster_search.rs`'s `run_capnp_catalog` function (examples/lj_cluster_search.rs:4038-6741). Catalog mode, or a set catalog endpoint, calls it (examples/lj_cluster_search.rs:2489). That call is built with the `bank-rpc` feature. The function drives `anneal_core::methods::cluster_hopping::run_with_bias_at_checkpoints` (src/methods/cluster_hopping.rs:3369).

## Start: configuration and identity

A replica reads its run name, ensemble, and replica id from the environment (examples/lj_cluster_search.rs:4072-4086) and computes the LJ system's canonical `SystemSignature` via `crate::catalog::lj::system_signature` (src/catalog/lj.rs:163) and its `DescriptorSpace` via `crate::catalog::lj::descriptor_space` (src/catalog/lj.rs:140). A `CooperativeRun` is constructed for the single local replica with its charged-work budget (examples/lj_cluster_search.rs:4090-4094). If an endpoint is given, a `CatalogClient` connects under the `CatalogIdentity` and attaches to the run (examples/lj_cluster_search.rs:4098-4121). A refused or unreachable coordinator leaves local execution active rather than failing the run.

Runtime configuration is a clone of the caller's `Config` (`run_cfg`, examples/lj_cluster_search.rs:4266). The acceptance law is copied from that config: `budget_window` is not forced on (examples/lj_cluster_search.rs:4281). `polish_records` is set to one full quench, `relax_steps` (examples/lj_cluster_search.rs:4437-4442). Two cooperative extensions are environment-controlled. The SOAP packing archive is fed from remote minima unless `CATALOG_COOP_WELLS` is `0` (examples/lj_cluster_search.rs:4324-4329), and only when the binary includes the `featomic` feature. Remote minima are queued for this chain's own bias only when `CATALOG_SHARED_BIAS` is `1` (examples/lj_cluster_search.rs:4334).

## The hop loop

`run_with_bias_at_checkpoints` (src/methods/cluster_hopping.rs:3369) drives the ordinary perturb-quench chain against a `BasinBias` keyed on `ClusterFingerprint` (examples/lj_cluster_search.rs:4544), calling back into the closure below every `checkpoint_interval` charged evaluations. The default interval is 500, or `CATALOG_SLICE` / `BANK_SLICE` (examples/lj_cluster_search.rs:4443-4448). Inside each hop, before the checkpoint fires:

- **Move selection**: the caller's `MoveLibrary` supplies the kernels (src/methods/cluster_hopping/moves.rs:112). `Config::recommended` selects `MoveLibrary::LeanBurst` at every size. An allocator chooses the arm when `allocate_moves` is on (catalog.org "learned allocation").
- **Screening**: the Bayesian cost-asymmetric screen and the quench predictor decide whether a partial relaxation is worth finishing (catalog.org "local search"); the return screen aborts trials heading straight back into the current basin.
- **Acceptance**: the Metropolis or budget-window temperature and the well-tempered basin bias jointly decide whether the quenched trial becomes the new live state. A tabu quarantine can refuse a return to a stalled funnel.
- **Stall response**: the chain is stalled once `quiet` reaches the larger of `escape_stall_patience` and `escape_stall_factor` times `longest_quiet` (src/methods/cluster_hopping.rs:5097). Those defaults are 5000 and 2.0 (src/methods/cluster_hopping/config.rs:2331). `directed_leave` is tested before `stuck` (src/methods/cluster_hopping.rs:11041). When `directed_leave` is set and more than one leave arm is enabled, the walk draws between those arms. When `directed_leave` is set and that draw does not apply, the walk selects `climb` by name and does not draw (src/methods/cluster_hopping.rs:11046). `PlateauClimb::Follow` can hand that leave to the stall-arm draw. When `directed_leave` is not set, `stuck` is set, and more than one stall arm is enabled, the arm is drawn (src/methods/cluster_hopping.rs:11048). `recommended_with_scales` turns on `trail` and `climb` (src/methods/cluster_hopping/config.rs:1944) (src/methods/cluster_hopping/config.rs:1945) and leaves `cap` off (src/methods/cluster_hopping/config.rs:2349). The call clock sets `directed_leave` when `escape_on_stall` is on (src/methods/cluster_hopping.rs:7643). On that preset the leave selects `climb` and does not draw. A fresh start is not that leave. It runs when `restart_on_stall` is on, the climb is off, and the chain is not rigid (src/methods/cluster_hopping.rs:7625). It draws `scaled_liquid_start` (src/methods/cluster_hopping.rs:7631). A finite quench of the right length is adopted as a restart (src/methods/cluster_hopping.rs:7636). That start does not restore the occupied funnel. When the cap turn is also on, `directed_leave` draws between `climb` and `cap` only (src/methods/cluster_hopping.rs:6397). `PlateauClimb::Follow` can instead hand `directed_leave` to the stall-arm draw.

None of this loop body talks to the coordinator. It is the same code path a solo run takes. The cooperative layer only enters at a checkpoint boundary.

## Checkpoint: conversation with the coordinator

The closure passed as `checkpoint` (examples/lj_cluster_search.rs:4691) receives a `ChainCheckpoint` (src/methods/cluster_hopping.rs:226), a read-only snapshot of the live chain: current state, best state, and every quench boundary and accepted transition since the last checkpoint.

When `CATALOG_EVIDENCE_ONLY` is `1`, unsettled charged work is recorded and the closure returns `CheckpointAction::Continue` (examples/lj_cluster_search.rs:4790 and examples/lj_cluster_search.rs:4796). That return is before `DescriptorSpace::describe` (examples/lj_cluster_search.rs:5158), before a probe (examples/lj_cluster_search.rs:5185), and before the population barrier (examples/lj_cluster_search.rs:5429). It does not call `record_slice`. The other checkpoints run these steps in order:

1.  **Charge the cooperative ledger.** Each quench boundary in the snapshot is recorded as `ChargeKind::BasinEscape`. Charged work that those boundaries do not cover is `AuxiliaryEvaluation`. A checkpoint with no charged work records an uncharged `LocalProposal`. One `CooperativeRun::record_work_batch` call writes the batch (examples/lj_cluster_search.rs:4906-4929). Executed transitions go through `CooperativeRun::record_executed_transition` (examples/lj_cluster_search.rs:4932-4946). This is `crate::cooperative_search::ledger::CooperativeLedger` (catalog.org "cooperative ledger and charge kinds"). The ledger is idempotent, so a retried checkpoint after a transient RPC failure does not charge the same work twice.

2.  **Register local-topology evidence.** `adaptive_catalog_operations` (examples/lj_cluster_search.rs:7261) reads unadopted probe transitions. A failed probe has action `probe`, is not validated, and carries a source gradient (examples/lj_cluster_search.rs:7273). When that source is already registered, the probe pushes `Unresolved` and does not push `RegisterCurrent` again. When it is not, `lj_catalog_candidate` is called. That call returns nothing when the Euclidean gradient norm is not finite or above 1e-5 (examples/lj_cluster_search.rs:6860) (examples/lj_cluster_search.rs:6861), when `describe` fails (examples/lj_cluster_search.rs:7156), or when the charged work does not fit a u64 (examples/lj_cluster_search.rs:7167). The gradient helper also returns nothing when the energy or a coordinate is not finite, or the lengths disagree (examples/lj_cluster_search.rs:6852). A stored source is kept when every component is below `record_gradient` (src/methods/cluster_hopping.rs:2868) (src/methods/cluster_hopping.rs:2885). The Lennard-Jones preset sets that threshold to 1e-3 per component (src/methods/cluster_hopping/preset.rs:31), so a stored source can miss the Euclidean 1e-5 test. On any of those empty results the loop continues and pushes neither `Unresolved` nor `RegisterCurrent` (examples/lj_cluster_search.rs:7298). A candidate that is present is pushed as `RegisterCurrent`, and the probe then pushes `Unresolved`. `Adopt` is pushed only after a validated transition (examples/lj_cluster_search.rs:7311 and examples/lj_cluster_search.rs:7375). Those operations are posted with `post_record_current` and `post_record_transition` (examples/lj_cluster_search.rs:4949-4996). The occupied minimum is sent only when it has changed (examples/lj_cluster_search.rs:4997-5016), because every registration asks the coordinator to validate it.

3.  **Offer one validated candidate.** Quench boundaries that converged with a retained gradient become `CatalogCandidate` values through `lj_catalog_candidate` (examples/lj_cluster_search.rs:7144). The candidate is kept only when the Euclidean gradient norm is at most 1e-5 (examples/lj_cluster_search.rs:6861). One offer is made per checkpoint, the lowest-energy one. It is skipped only when its energy is within 1e-9 of `last_offered` and the coordinates match (examples/lj_cluster_search.rs:5072). It is posted with `CooperativeRun::post_offer_candidate` (examples/lj_cluster_search.rs:5063-5079). The coordinator runs candidate validation (`CandidateValidator`, catalog.org "system signature and candidate validation") and, if it passes, attempts admission into `BasinCatalog` (catalog.org "active basin catalog").

4.  **Report the current position.** It asks `DescriptorSpace::describe` for the descriptor of the current state (examples/lj_cluster_search.rs:5158). A failed describe returns through `continue_checkpoint` (examples/lj_cluster_search.rs:5161), which records a slice (examples/lj_cluster_search.rs:3671). This runs on the checkpoints that reach it, including those that later reconfigure. It is not an identity claim: it reports wherever the chain stands, mid-hop or not. Only the offer in step 3 feeds the identity tier.

5.  **A due probe can return before the barrier.** On a probe interval the checkpoint may poll `boundary_crossing` and return a `ProbeProposal` (examples/lj_cluster_search.rs:5185), or return from the fixed probe, before it reaches the population barrier. That return does not service the barrier on this visit.

6.  **Service the population barrier.** The checkpoint answers the current synchronous population epoch: `join_population` when it should submit, `poll_population` when it is waiting, and `abstain_population` when it has nothing valid on file (examples/lj_cluster_search.rs:5429-5476). A checkpoint often finds the chain mid-hop with nothing yet valid. Silence there would leave the epoch waiting. Abstaining lets the epoch close without this replica (catalog.org "Feynman-Kac population epochs").

7.  **Act on a ready population plan.** If the barrier just closed (`PopulationSynchronizationOutcome::Ready`), the replica reads its parent from the `PopulationEpochPlan` (examples/lj_cluster_search.rs:5477-5519). When `CATALOG_SHARED_BIAS` is `1`, the parent's coordinates are queued for this chain's bias. Unless `CATALOG_COOP_WELLS` is `0`, and the binary includes the `featomic` feature, the parent's SOAP cloud mean is folded into the shared packing archive (examples/lj_cluster_search.rs:5492). The example requires only `bank-rpc` (Cargo.toml:368), so the fold is absent until `featomic` is enabled as well. The occupancy rule (examples/lj_cluster_search.rs:5520-5620) keeps a replica on its own champion, may copy a deeper isomer of the same packing from another replica, and does not copy a parent from a different packing. A surplus body can leave through `featomic_hop::surplus_reseed`. The move returns through `population_reconfiguration` (examples/lj_cluster_search.rs:3714) as `CheckpointAction::BoundaryProposal`, and the checkpoint skips the ordinary policy decision below.

8.  **Ask for a policy.** When no population reconfiguration fires, `CATALOG_SYNC_POLICY=1` waits and calls `CooperativeRun::policy_input_with_lambda`. Otherwise the request is asynchronous and calls `try_policy_input_with_lambda`, so a decision can act on a slice-old snapshot (examples/lj_cluster_search.rs:5913-5936). The descriptor is the one step 4 already computed. `decide` runs the pure `CatalogPolicy::decide` (catalog.org "catalog policy") against the coordinator's returned `CensusEvidence` and `ActiveCatalogRelation`.

9.  **Act on the policy decision.** `ContinueLocal` does nothing further this checkpoint. `Exploit` may adopt the coordinator's incumbent (`try_sample_candidate`, action `catalog_incumbent`, examples/lj_cluster_search.rs:6289-6321). `Explore` asks for a descriptor hole (`descriptor_hole`, action `catalog_explore`, examples/lj_cluster_search.rs:6624-6663). `Leave` can reseed or move to another catalog entry (action `catalog_leave`).

10. **Record the slice trace.** Paths that reach a policy decision record a `SliceTrace` (catalog.org "CooperativeRun composition layer") via `CooperativeRun::record_slice` before they return (examples/lj_cluster_search.rs:6670), so `json_lines` can carry that checkpoint. The evidence-only return does not call `record_slice`.

## Polish and offer

Separately from the checkpoint cadence, `Config.polish_records` (src/methods/cluster_hopping/config.rs:1373) is a step count. It lengthens the relaxation of a new record, and of a basin visit, not of every hop. `run_capnp_catalog` sets it to `relax_steps` (examples/lj_cluster_search.rs:4442). `recommended_with_scales` sets `relax_steps` to 1000 (src/methods/cluster_hopping/config.rs:1965) and leaves `polish_records` at 0 (src/methods/cluster_hopping/config.rs:2369). With the count above zero, the extra steps run when the record moves, and also when a basin visit falls due after four times that many charged spent since the last polish (src/methods/cluster_hopping.rs:11468). That visit wait ignores branch charges and observed-basis charges (src/methods/cluster_hopping.rs:7543 and src/methods/cluster_hopping.rs:11302). A target or a caller stop skips both (src/methods/cluster_hopping.rs:11470). The visit test does not read `remaining()`. A solo run leaves `polish_records = 0`, which skips this path. An offer in step 3 is kept only when the Euclidean gradient norm is at most 1e-5 (examples/lj_cluster_search.rs:6861).

## Population epoch: reconfiguration

When enough replicas have joined a population epoch (`SynchronousPopulation`, catalog.org "Feynman-Kac population epochs"), the coordinator ranks the submitted `PopulationMember` entries (`rank_population`), builds the bounded log-weight selection potential from `SelectionCoefficients`, draws parents by systematic resampling at a replayable per-epoch offset (`epoch_systematic_offset`), and caps family sizes (`cap_families`). The resulting `PopulationEpochPlan` is what step 7 above consumes. Genealogy diagnostics (Kish effective sample size, unique parents, max and variance of family size) are computed alongside the plan for later analysis, not consumed by the replica itself.

## Reconfiguration and back to hopping

After a population reconfiguration or a boundary-crossing proposal is accepted, the checkpoint returns control to `run_with_bias_at_checkpoints`, which relaxes the new candidate state through the ordinary quench and re-enters the hop loop. The chain's own history (bias deposits, best-known state, tabu list) survives the reconfiguration; only the live state changes. The next checkpoint resumes at step 1.

## Termination and the run trace

The loop ends when the ledger reaches its target, the caller stop is raised, or `remaining()` is zero (src/methods/cluster_hopping.rs:6815). When `max_hops` is set, it also ends once `hops` reaches that cap (src/methods/cluster_hopping.rs:6823). A finished checkpoint interval is still emitted when nothing remains to charge. The same three tests skip a side call (src/methods/cluster_hopping.rs:3746). `polish_records` skips on a target or a caller stop only (src/methods/cluster_hopping.rs:11470). `polish_on_improve` also returns when nothing remains (src/methods/cluster_hopping.rs:5829). `Ledger::spent` (src/methods/cluster_hopping.rs:1405) is the charged count. The example writes `CooperativeRun::json_lines` to `CATALOG_TRACE` when that variable names a path, and otherwise to stderr (examples/lj_cluster_search.rs:6723-6740). The trace is the newline-delimited event stream (catalog.org "CooperativeRun composition layer") from which every mechanism's contribution to the run can be replayed after the fact: which checkpoints offered a candidate, which were rejected and why (`PolicyReason` codes), which population epochs this replica joined versus abstained, and the charged-work ledger that makes cross-replica comparisons auditable (catalog.org "paired-seed evaluation methodology").

A separate observer may poll aggregate status through `examples/catalog_status.rs`, which calls `CatalogClient::observer_status` (src/catalog_rpc/client.rs:972). That operation checks identity. The usage line requires `SIGNATURE_HEX` with the campaign and the ensemble (examples/catalog_status.rs:8). `system_identity_rejection` rejects a mismatch on any of those three (src/catalog_rpc/server.rs:5766). No replica slot or journal entry is required. The identity-free read is `CatalogClient::observe` (src/catalog_rpc/client.rs:292), matching `Coordinator.observe` (catalog.org "Cap'n Proto catalog protocol").

## Dataflow diagram

``` dot
digraph composition {
  rankdir=LR;
  fontname="Jost";
  graph [fontname="Jost"];
  node [fontname="Jost", fontsize=12, shape=box, style=filled, fillcolor=white, color="#004D40", fontcolor="#004D40"];
  edge [fontname="Jost", fontsize=11, color="#004D40", fontcolor="#004D40"];

  subgraph cluster_local {
    label="Local search (per hop)";
    fontname="Jost"; color="#004D40";
    move [label="Move kernel\n(allocator-selected)"];
    screen [label="Screen /\nquench predictor"];
    quench [label="Full quench\n(WarmLbfgs)"];
    accept [label="Accept /\nbasin bias"];
    stall [label="Stall response\n(climb, tabu, symmetrise, path)"];
    move -> screen -> quench -> accept;
    accept -> move [label="continue hopping"];
    accept -> stall [label="no improvement\nfor too long"];
    stall -> move;
  }

  checkpoint [label="Checkpoint\n(every N charged evals)", shape=diamond, fillcolor="#F1DB4B"];
  accept -> checkpoint [label="charged work\nreaches interval"];

  subgraph cluster_coop {
    label="Cooperative layer (per checkpoint)";
    fontname="Jost"; color="#004D40";
    ledger [label="Cooperative ledger\n(charge kinds)"];
    validate [label="Candidate validation\n(system signature)"];
    catalog [label="Active basin catalog\n+ census"];
    policy [label="Catalog policy\n(pure decision)"];
    transport [label="Boundary transport /\ntarget-free proposal"];
    ledger -> validate -> catalog;
    catalog -> policy;
    policy -> transport [label="Exploit / Explore / Leave"];
  }

  checkpoint -> ledger [label="record_work_batch"];
  checkpoint -> validate [label="post_offer_candidate"];
  checkpoint -> policy [label="policy_input_with_lambda /\ntry_policy_input_with_lambda, decide"];
  transport -> checkpoint [label="BoundaryProposal", color="#FF655D", fontcolor="#FF655D"];

  subgraph cluster_pop {
    label="Population epoch (periodic barrier)";
    fontname="Jost"; color="#004D40";
    barrier [label="SynchronousPopulation\n(join / poll / abstain)"];
    rank [label="rank_population\n(energy, novelty,\nscarcity, uncertainty)"];
    resample [label="Systematic resampling\n+ family cap"];
    plan [label="PopulationEpochPlan"];
    barrier -> rank -> resample -> plan;
  }

  checkpoint -> barrier [label="join_population /\npoll_population /\nabstain_population"];
  plan -> checkpoint [label="Ready:\nparent + rejuvenation draw", color="#FF655D", fontcolor="#FF655D"];

  checkpoint -> move [label="Continue\n(back to hop loop)"];

  rpc [label="Cap'n Proto protocol\n(catalog_rpc)", shape=box, fillcolor="#F1DB4B"];
  observer [label="Observer status\n(catalog_status)", shape=box];
  validate -> rpc [style=dashed, dir=none];
  catalog -> rpc [style=dashed, dir=none];
  barrier -> rpc [style=dashed, dir=none];
  rpc -> observer [label="read-only status"];
}
```

## Corrections and precise terminology

The source files and line numbers below show where the implementation qualifies three claims in the walkthrough.

### The five-fold typed design

"Five-fold" names the crate's own component algebra, not a separate cooperative-layer invention: every chain runs the same typed `Sampler<T>` point built from five interchangeable traits, the "IISE manuscript" algebra each trait's own header comment cites directly: `Cool : N -> R_>0` (src/cool.rs:1, non-increasing cooling schedule), `Neigh : S -> 2^S` (src/neigh.rs:1, neighborhood relation, law L1: symmetric), `Move : S x R_>0 -> Delta(S)` (src/movekernel.rs:1, temperature-indexed proposal kernel, law L2: support contained in the neighborhood), `Accept : R x R_>0 -> [0,1]` (src/accept.rs:1, acceptance rule, law L3: downhill always accepted, law L4: acceptance non-decreasing in temperature), plus the implicit objective (Obj). `SaVariant::checked` / `checked_with_sweep` (src/laws.rs:1-7) validate a specific tuple of components against all four composition laws, the first three as Boolean witnesses and all four as executable proptest sweeps. This is the README's "same five-component algebra (Obj / Cool / Neigh / Move / Accept)" (README.md:9), named precisely.

### Transport: Cap'n Proto RPC with a single-coordinator journal

There is no nng catalog transport and no raft-style or other distributed consensus for the catalog: one coordinator process owns the journal. What is actually there:

- Transport: two-party Cap'n Proto RPC on TCP. `Catalog.capnp` defines `Coordinator`, `Session`, and `Subscriber`. A replica calls `attach` with its identity and a subscriber capability, then `Session.call` carries the existing `CatalogRequest` / `CatalogReply` payload so journal identity and every operation handler stay unchanged. `Coordinator.observe` needs no identity.
- Coordination: `CatalogServer::start` binds one socket and runs a single `RpcSystem` accept loop on a dedicated thread with a tokio `LocalSet` that owns coordinator state. Candidate validation that does not depend on that state runs on a rayon pool and is awaited before the request is applied. The coordinator pushes `CoordinatorEvent` values to every attached subscriber when an epoch closes, when the roster changes, and when a replica retires.
- Durability: a single append-only request journal (`append_journal` / `replay_journal`), replayed at startup and keyed by `(replica, event_sequence)` so a restarted coordinator recovers the same state a live one would have, and a resent request after a dropped reply is a no-op rather than a double-charge. This is crash recovery for one process, not agreement among several.

Anywhere the narrative above says "the coordinator" it means this: one process, one LocalSet, one journal. A second coordinator process pointed at the same journal path would corrupt it; nothing in this crate arbitrates between two.

### neus_bridge: the bridge layer between chains holding different minima

[neus_bridge](catalog.md) supplies the machinery of the bridge layer: an image string between two validated catalog basins, Voronoi-region membership, and flux-balance weight transfer producing a committor surrogate along the channel. The wiring closes the loop the other cooperative mechanisms open. The [spectral referee](catalog.md) names the seam. Nothing in the coordinator inserts a bridge, so the bridge map stays empty. The assignment poll (src/catalog_rpc/server.rs:1659) and the crossing report (src/catalog_rpc/server.rs:1705) are still served, and a poll of an empty map returns no bridge. When `CATALOG_BRIDGE` is `1` (examples/lj_cluster_search.rs:4346), the run loop jumps to a stored entry state when one exists and reports region changes of the live descriptor as crossings. Confinement is soft: crossings are recorded rather than moves rejected, so no chain's acceptance rule changes. The variable turns that flag on only for the value 1 (src/env.rs:23). `CATALOG_SHARED_BIAS` uses the same test.
