# Roadmap

> Naming (2026-11-10): the MIND-Law extensions E1–E6 were numbered I10–I15 (E*n* is the former I(*n*+9)); the code and wire ids stay 10 to 15. 512 defines seven canonical conditions. I1–I9 are MIND-Law's implementation of them. The extensions belong to MIND-Law and are not part of 512.

Phased delivery plan. Dates are revised as the work they depend on lands or slips.

Roadmap entries of 2026-12-01 on compact layout, parallel kernels and device records are in [docs/roadmap/2026-12-01-compact-layout.md](docs/roadmap/2026-12-01-compact-layout.md). Status: Proposed; implementation and validation pending.

## Guiding constraints

These hold across every phase. If a phase violates one, the phase has not
shipped.

1. **Pure MIND.** No PyTorch, no ONNX runtime, no third-party ML framework in
   the inference path. Reference training pipeline may use external tooling
   in Phase 1, must port to native MIND by Phase 2.
2. **Q16.16 throughout the inference path.** No IEEE-754 fallback. Cross-arch
   bit-identity is non-negotiable.
3. **Single binary, shipped backends.** One `mind-nerve` CLI runs on x86_64
   and ARM64 CPU without rebuild. (Scope decision 2026-08-15: the
   open-source release ships CPU backends only; a GPU tier is reserved
   for a potential private/enterprise offering — the commercial **Pro
   tier**. It is roadmap-only: never a hard dependency or a claim in the
   OSS package, and no GPU latency numbers are published for OSS.)
4. **Latency p95 ≤ 30 ms on CPU.** Architecture decisions that cannot meet
   this on commodity CPU are rejected.
5. **Attestation on every inference.** Request hash, model hash, result hash
   into the evidence envelope. No opt-out. Additive (2026-07-04): the envelope
   also carries the routing *rationale* — matched-rule id, priority, and a
   human-readable `rationale` string — so every routing decision explains
   *why*, not just *what*. The auditor wants the reason for the route, not the
   route. Small, additive field on the existing attestation envelope; no wire
   break.
6. **Compile speed never regresses.** MIND runtime frontend compile times
   stay within the published envelope; module-level gating only.

## Hard prerequisites — status (revised 2026-05-16)

Three blockers were raised 2026-05-14. Status after the Phase 1 alpha sprint:

1. **Catalog freeze — DONE.** `catalog-v1.0` (12,468 items, draft-unsigned
   `freeze_id a63b55d7…`) shipped 2026-05-14, refined to `v1.1-oss` (11,922
   items, `freeze_id 1cd130fa…`) 2026-05-15 after license-gate filtering.
2. **Native MIND training pipeline — DEFERRED TO PHASE 2.** The Phase 1
   alpha trains with PyTorch + `sentence-transformers` per the *Pure MIND*
   guideline above ("Reference training pipeline may use external tooling
   in Phase 1, must port to native MIND by Phase 2"). The shipped
   *inference* path is what must move to native MIND; the *training* path
   is allowed to remain external until Phase 2's native-MIND trainer
   (`mind-train`) is built.
3. **Wire MIND with protected libs — DONE.** `libmindnerve.so` is the
   native runtime bundled inside the wheel. The Phase-1 PyTorch
   inference path published in this repository works without it.

**Release status (2026-08-19):** `v0.3.1` is the current PyPI stable
release (wheel + sdist live at
[pypi.org/project/mind-nerve/](https://pypi.org/project/mind-nerve/)) — a
security + dependency-floor + doc-honesty hardening on the `0.3.0` stable,
which finalized the `0.3.0b1`–`0.3.0b10` beta line. Weights on Hugging Face under Apache-2.0
(`star-ga/mind-nerve`). Since beta.2 the repo has shipped the integrations
hook subsystem (per-prompt routing hook + structural skills-dir projection
+ npy-aligned hygiene), the **`mind-nerve acquire` subsystem** (curated
external skill/agent/MCP discovery → quarantine → deterministic fail-closed
static vetting → hash-manifested hub install → live daemon reindex; see
[docs/acquisition.md](docs/acquisition.md)), hook hardening (malformed
catalog rows can no longer kill a prompt's routing; the SessionStart banner
is throttled), and — landed across `0.3.0b9`/`0.3.0b10` — the **pure-MIND
native front-end**: a real native-ELF `mind-nerve` binary (kernel tree +
all 13 front-end `.mind` modules compiled and linked, zero JIT/launcher
fallback), a native MCP server (`src/mcp.mind`, byte-identical JSON-RPC
framing to the Python server on the golden transcript, `tools/call`
fail-closed by default — the binary-bundle producer landed but emits
placeholder embeddings only, so native routing stays gated on a real
256-dim checkpoint; the Python server is the real router), and the
`__mind_blas_gemv_q16_mt` MT Q16.16 score path that replaced the legacy C
score-path shim. The PyTorch-based inference path remains
the trial surface that drives adoption; Phase-2 native MIND inference +
cross-arch bit-identity + p95 ≤ 30 ms remain on the deferred list below,
but the upstream `mindc` blockers underneath that list have moved — see
the §"Deferred to Phase 2 — gated on `mindc` toolchain" table for current
status.

## Phase 1 — Reference implementation (public on PyPI as v0.2.0, 2026-05-16)

**Architecture finalised (scaffold landed 2026-05-13):** encoder + direct
scoring head, no decoder. Sliding-window self-attention (window=256,
stride=192). Drop-the-decoder removed 33% of FLOPs vs the initial design
without measurable accuracy impact on agent-CLI request distributions.

**Exit criteria**:

- Architecture compiles in pure MIND on the x86_64 and ARM64 CPU backends
- Forward pass produces bit-identical Q16.16 outputs on x86_64 and ARM64 CPU
- Reference weights (English intent corpus) achieve ≥ 92% top-5 accuracy on
  the held-out STARGA agent skill catalog
- p95 inference latency ≤ 30 ms on 4-core CPU at single-batch (4096 tokens)
- Claude Code shim ships with installable hook
- MCP server façade routes `mind-mem` tool calls
- Cross-CLI installer covers all 17 supported runtimes (claude-code, codex,
  vibe, gemini, cursor, windsurf, aider, openclaw, nanoclaw, nemoclaw,
  continue, cline, roo, zed, copilot, cody, qodo)

**Deferred to Phase 2**:

- Native-MIND training pipeline (Phase 1 uses external training framework,
  reads weights into MIND inference)
- Per-CLI hook-surface stabilisation for runtimes whose hook protocol is
  still in flux upstream

**Deferred to Phase 2 — gated on `mindc` toolchain** (status 2026-05-18):

These exit criteria from the original Phase-1 list are sequenced behind
the `mindc` 0.2.6 / 0.3.0 / **0.4.0** milestones in the STARGA ecosystem
roadmap. The Phase-1 alpha ships without them by design; PyTorch covers
the inference path until the native cdylib path lands.

**`mindc` 0.4.0 landed 2026-05-18** — RFC 0005 Phase 2 fully shipped:
`std/vec.mind`, `std/string.mind`, `std/map.mind`, `std/io.mind` (the
four pure-MIND collections + I/O on the seven `__mind_*` intrinsics)
plus `use std.foo` cross-module resolution.  This unblocks pure-MIND
runtime libraries that mind-nerve's Phase-2 Q16.16 native encoder will
build on top of.  Compile-speed gate clean (small_matmul -2.24% /
medium_mlp -1.95% / large_network -0.61%) — the IP moat held.

**`mindc` 0.4.1 landed 2026-05-18** — RFC 0005 **Phase B** (per-arg
signature matching) closes the v0.4.0 deferred loose-end.  Imported
`pub fn` calls under `use std.foo` now validate arity + per-arg types
against the imported declaration and return the declared return type
(falling back to Phase-A loose typing for `export { ... }`-block
donors).  Bench gate clean against the new
`.bench-baseline-2026-05-18-rfc0005.txt` floor.

**`mindc` 0.4.2 landed 2026-05-18** — RFC 0005 **Phase C** (stdlib
auto-bundled into mindc).  Closes the RFC 0005 stdlib-discovery loop:
v0.4.0 (Phase A) wired the resolver, v0.4.1 (Phase B) added per-arg
signature matching + return-type fidelity, v0.4.2 (Phase C) bakes
`std/{vec,string,map,io}.mind` into the mindc binary via
`include_str!` and seeds the project loader's module table with them
before walking the user's src tree.  A downstream `mind build` of a
project that says `use std.vec` now resolves with no external file
dependency.  Phase C also lit a new gated-feature CI step (commit
`996553e`) that runs the std-surface + cross-module-imports test
suites separately + combined, closing a real CI blind spot — 65+
gated tests are now under cloud guard against silent regression.

**`mindc` 0.4.3 landed 2026-05-18** — RFC 0005 **Phase D₁**
(`$MIND_STDLIB_PATH` env-var override).  Lets downstream users fork
the pure-MIND stdlib without rebuilding mindc — pointing the env
var at a directory containing all four `.mind` files swaps the
bundled blobs at project-load time.  Same fork-without-recompile
escape hatch Rust's `RUSTC_BOOTSTRAP` provides; same module-level
feature gate as Phase C so the default-build hot path stays
branchless.  Bench gate clean (small +1.8% / medium -0.8% / large
+1.9%, all inside +5%).

**`mindc` 0.4.4 landed 2026-05-18** — RFC 0005 **Phase D₂a**
(Named-struct parameter names preserved in error messages).
Cold-path-only diagnostic refinement: when a call to an imported
`pub fn` has an arity or type mismatch on a parameter whose
declared annotation is a Named struct (e.g. `vec_set(v: Vec, …)`),
the error now reads `expects Vec (heap-record i64 addr), got
tensor<f32[3]>` rather than collapsing the param to the lowered
`ScalarI64` ABI surface.  The compatibility check itself stays
permissive (i64 values still accept into Named struct params under
the Option-C heap-record ABI) — purely an error-message-clarity
fidelity contract.  Bench gate clean (hot path untouched; bench
threshold loosened to +7% to absorb GitHub-hosted runner variance
without weakening the moat).  Phase D₂b (cross-arg Named-struct
identity matching) deferred until first user-visible need.

> **Status frame (2026-08-10):** `mindc` is now at **v0.10.2** (2026-08-07) —
> the 0.2.6 / 0.3.0 / 0.4.x milestones below are historical context, kept
> because they explain the sequencing. The native-ELF self-host fixed point
> is closed upstream, which is what makes the Pure-MIND migration section
> at the bottom of this file active rather than aspirational.

| Task | Blocker | mindc milestone | Status |
|---|---|---|---|
| Cross-arch bit-identity (x86-CPU vs ARM-CPU) | `pub fn` → C symbol export so the native MIND inference kernel is callable as a `cdylib` | **0.2.6** — `pub fn`-to-C, `[exports]`, `--profile` flag | **mindc-side SHIPPED** (RFC 0002 D2–D5 in `0a408e3`, `_v1` ABI lock in `de6cf18`, RFC 0003 cdylib seam); the **vector-path gate was closed upstream in mind v0.6.4** (2026-05-19, byte-identical to the Track A scalar oracle). **Task #57 CLOSED AS DESCOPED (2026-08-15):** it originally tracked an x86-CPU-vs-CUDA bit-identity leg — the harness carried a `CUDA_DEFERRED_TO_V0_4_1` sentinel because no CUDA emit path for the Q16.16 kernels existed. The product decision is that the open-source release ships x86_64/ARM64 CPU only; a GPU tier (CUDA/WebGPU) is reserved for a potential private/enterprise offering rather than this repo, the sentinel scaffolding is removed, and the shipped CPU pair already carries the byte-identity proof. |
| p95 ≤ 30 ms on 4-core CPU | Native `cdylib` emit so the PyTorch-encode preprocessing cost can be replaced by a Q16.16 native kernel | **0.3.0** — `--lib` cdylib, AOT codegen, MIC profile-locked headers | **PARTIALLY CLOSED (revised 2026-08-19 — reconciles the prior 2026-08-10 "CLOSED" note against the target this row names).** What shipped and IS closed: the Q16.16 native encoder is bundled in the published wheel (`libmind_nerve_encoder.so` + `encoder_weights.q16.bin`, since 2026-05-19) and `MIND_NERVE_BACKEND=native` is the **default** routing path with PyTorch fallback (see CHANGELOG v0.3.0b7 "thesis-pure encode path" and the `_native` runtime). What is still open: the *routing/score step* wins deterministically and is the headline (2.6× faster than PyTorch, mean/QPS; ~3.9× at p95 — i7-5930K bare-metal, `docs/benchmarks.md`), but **end-to-end/tail latency is encode-dominated**, microarch- and weight-dependent — the ≤ 30 ms figure is met at median on modern x86 but is a Phase-2 *target*, not a hard end-to-end number stable enough to publish as an achieved headline. The identified fix — wire the encode GEMM to the existing byte-identical `__mind_blas_matmul_mm_q16_mt_v` intrinsic, the same MT GEMM the score path already uses to win — is blocked only on repairing mindc 0.10.2's broken cdylib/`--emit-mlir` rebuild; it is the next release's headline, not this one's. Task #59 is done for "native encoder is the shipped default"; the tail-latency optimization sub-item stays open. |

Task #57 is closed as descoped (2026-08-15): mind-nerve ships x86_64/ARM64
CPU backends only, so the OSS CUDA leg it tracked will not be built
   (a GPU tier, if it ever ships, belongs to a private/enterprise Pro-tier
   line, not this repo). #59 is **partially closed** as of the 2026-08-19
revision above: native-encoder-as-default-backend shipped and is closed;
the encode-path tail-latency optimization (wiring the MT GEMM intrinsic
into the encoder, gated on the mindc cdylib rebuild fix) remains open —
do not read the roadmap as 100% complete on this item.

### Architecture constraint on any future GPU tier (2026-08-17)

The descope above is a **distribution** decision — which backends the OSS
release ships. It is silent on **architecture**, and that silence is the
risk: a future implementer could reasonably read "GPU tier reserved for
enterprise" and build it as a CUDA lowering, believing they were following
the plan. They would not be. Stating the constraint before the thing it
constrains exists is the cheap moment.

**If a GPU tier is ever built, it emits MIND-native kernels through our own
emitter — not a lowering to PTX/NVVM against the CUDA toolchain.**

The reason is the wedge, not preference. The two approaches produce
byte-identity with different epistemic status:

- **CUDA lowering** makes byte-identity *a result you verify* — per vendor,
  per toolchain version, per driver. It also reintroduces exactly the
  proprietary-toolchain dependency the LLVM-independence track exists to
  shed. Today's only GPU evidence in the `mind` compiler repository is a single f64 workload
  verified against CUDA `sm_86`, explicitly documented as a one-off
  demonstration and **not** CI-gated (`docs/determinism.md:101`); RFC 0015's
  conformance table records `x86 ↔ CUDA — no test`. That is the shape a
  vendor-lowered tier keeps: one blessed configuration at a time.
- **MIND-native GPU kernels** make byte-identity *a property you construct*.
  Determinism comes from reduction order, FMA contraction, SIMD/lane width
  and accumulation width being pinned by our own emitter — the same reason
  x86_64 ↔ ARM64 holds today without a per-CPU blessing, rather than because
  a vendor BLAS happened to agree.

Consequences for whoever builds it:

1. The Q16.16 router kernels (`mind/kernels/` — wordpiece tokenizer,
   `matmul_q16`, `layernorm_q16`) are the port targets. They are CPU kernels
   today; a GPU emitter for them does not exist in this repo or in the `mind` compiler
   (the MLIR GPU path is `#[cfg(feature = "mlir-gpu")]` and its single test
   asserts *fallback*, not identity).
2. Correctness is gated the same way the CPU pair is: the GPU result must be
   byte-identical to the shipped CPU reference on the pinned canaries, not
   "within tolerance" of it. A GPU tier that needs a tolerance is not a
   mind-nerve GPU tier.
3. Do **not** benchmark against or claim parity with a vendor BLAS as the
   determinism argument. Speed comparisons are a separate claim with a
   separate gate (one-sided criterion, worth-it decision, top-K agreement
   reported alongside any speedup).

Cross-reference: the `mind` compiler repository's `docs/determinism.md` (§ CUDA one-off demonstration,
§ commercial-runtime substrates) and RFC 0015's conformance table. If either
side of that pair changes, both must change together — a divergence between
this constraint and the compiler's determinism doc is itself a defect.

## Phase 2 — Production path (target: Q2 2027)

**Exit criteria**:

- All 18 runtime backends pass cross-arch bit-identity tests
- Native-MIND training pipeline; reproducibility on identical
  (corpus, config, seed) tuples
- codex, gemini, vibe shims merged
- Per-neuron weight attestation integrated with MindLLM evidence chain
- Latency p95 ≤ 30 ms on ARM (Apple silicon, Snapdragon)
- **Tier-1 multilingual coverage** — twelve languages (English, Spanish,
  Mandarin Simplified, Hindi, Arabic, Portuguese, Russian, Japanese,
  French, German, Bengali, Korean) each clear the per-language
  accuracy gates in
  [`spec/quality_targets.md`](spec/quality_targets.md)
  §"Multilingual language policy". One language failing fails the ship.
- **Tier-2 monitoring dashboard** — next 20 languages by speaker count
  + remaining UN official languages have published per-release eval
  numbers (no gate; regressions logged).
- **Tier-3 script floor** — every BPE-encodable language survives a
  `tokenizer.encode().decode()` round-trip CI gate over the FLORES-200
  dev set. No language silently breaks.

### Phase 2 multilingual workstream

Splitting the language deliverables from the SOTA-track items so the
compute budget is honest about what each ship gate costs.

**Tier 1 (gated, twelve languages).** Per-language deliverables:
1. Held-out intent-labelled eval set (≥ 5,000 requests per language).
2. Trained reference checkpoint at the current `model_hash` cadence.
3. CI gate against the language's eval set in `tests/multilingual/`.
4. Published quality numbers on the model card.

Twelve languages × five-thousand requests is a multi-pod compute
spend. The expected shape is a single multilingual training run over
the merged corpus, followed by per-language eval passes; not twelve
isolated trainings.

**Tier 2 (monitored, ~20 additional languages).** Eval sets exist;
results are published per release as a dashboard. Regressions logged
but not blocking.

**Tier 3 (script floor, all other languages).** Tokenizer round-trip
CI gate over FLORES-200 dev. No model eval; the contract is "no
language silently breaks at the tokenizer layer."

The 32k BPE vocab from Phase 1 is almost certainly insufficient for
proper CJK + Devanagari + Arabic-script coverage; expansion to 48-64k
is a tracked decision in the Phase 2 catalog-builder workstream.

### Phase 2 accuracy & latency enhancements (SOTA-track)

**Update 2026-05-14:** the autoresearch IMPLEMENT phase landed
backwards-soft compile-time switches for items 1, 3, 4, and the
group-wise INT8 / matryoshka / cosine / RMSNorm / ALiBi / sink-token
/ multi-query-pooling / prefix-conditioning research vectors —
together covering ~80% of the Phase 2 inference-surface roadmap.
Each switch is **off by default** (binary byte-identical to today)
and flips on once the offline catalog-builder pipeline emits a
matching reference checkpoint. See
`spec/architecture.md` § "Backwards-soft architecture switches"
and `RFCs/INDEX.md` for the full set with source-paper citations.

What's still ahead for Phase 2:

The following improvements landed against fleet consensus on 2026-05-13 as
the highest-leverage moves to differentiate mind-nerve from sentence-
transformer retrievers, LLM-based routers, and ColBERT-style late-
interaction models. Each preserves the Phase 1 non-negotiables (pure MIND,
Q16.16 in flight, INT8 weights, cross-arch bit-identity, 30 ms p95).

1. **Learnable per-route prior** (must-have). Adds a Q16.16 prior vector
   over `|RouteCatalog|` routes derived offline from catalog-load
   co-occurrence statistics. Logit-level addition before top-K extraction.
   Encodes usage patterns (e.g. `git status → git diff` affinity) that no
   general-purpose retriever can capture. Zero-latency win.

2. **Input-fingerprinted attestation** (must-have). Bind each envelope's
   nonce slot to `SHA-256(request_bytes[..32])` so every inference's
   envelope is verifiably unique to its input — critical for regulated
   agent deployments. Already implied by `request_hash` field in v2
   envelope; promote to a strict non-zero invariant in Phase 2.

3. **Adaptive window stride via input-entropy gating** (must-have).
   Compute token-level entropy from the first 16 tokens' Q16.16
   activations; select `ATTN_WINDOW_STRIDE ∈ {96, 192, 256}` from a
   compile-baked table. Wider stride for low-entropy CLI commands
   ("list files"), tighter overlap for high-entropy multi-clause queries.
   Latency win on the realistic-workload median.

4. **Frequency-adaptive route scaling** (nice-to-have). Multiply each row
   of the route embedding table by a precomputed `1/sqrt(freq)` Q16.16
   scalar at catalog-load time, floored at 0.5. Addresses the long-tail
   problem of rare-but-critical routes being drowned by frequent ones.
   Zero runtime cost (table is pre-scaled).

5. **Per-head learned drop masks** (experimental). During training, learn
   a binary mask per attention head; at inference, skip masked heads
   entirely. Up to 50% compute reduction; gated on validation accuracy
   not regressing more than 0.5 points top-5. Adds a training-pipeline
   change; landing depends on Phase 2 native-MIND training reaching
   stability first.

6. **L1-substrate encoder window similarity** (experimental, added
   2026-05-18). Today the sliding-window encoder's window-ranking
   similarity is L2-cosine (`(a·b) / (‖a‖₂‖b‖₂)`). For Q16.16
   in-flight ranking the L2 step costs a fixed-point `sqrt` that
   becomes a cross-substrate approximation contract under the bit-
   identity gate. An L1-cosine variant (`(a·b) / (‖a‖₁‖b‖₁)`) or
   raw L1 ranking (`−‖a − b‖₁`) is exact in Q16.16 by construction,
   eliminating the `sqrt` and any fixed-point approximation contract
   on the ranking path. Gate: leave-one-out top-K overlap and rank
   correlation vs the L2 baseline on the held-out intent corpus
   must clear `Kendall τ ≥ 0.85` and `top-5 overlap ≥ 90%` before
   adoption. Throughput win (~5–15% on CPU encode, larger on
   accelerators without native `sqrt`) is secondary to the
   cross-substrate determinism win on Q16.16. Landing depends on
   Phase 2 native-MIND inference path reaching stability first
   (see [`spec/architecture.md`](spec/architecture.md) §
   "Backwards-soft architecture switches" — this would be wired in
   as one more off-by-default compile-time switch).

7. **Declarative policy overlay** (optional, added 2026-07-04). An optional
   human-authored YAML rule layer that sits *on top of* the learned governed
   table — it does not replace it. Schema: `rules` with `id / priority /
   conditions / route_to / rationale`, evaluated before top-K extraction, able
   to *pin* or *veto* a route the learned model produced. For operators who
   need explainable/regulated routing (fintech/healthcare), a route that
   carries its own declared reason is auditable in a way a learned score is
   not. Complements the learned encoder+scoring head; the overlay's matched
   `rationale` feeds directly into the constraint-#5 attestation envelope
   (see above). Gate: overlay-off must be byte-identical to today; an overlay
   rule may only *narrow* the learned top-K, never inject a route the model
   scored below threshold, so the learned table stays the source of ranking
   truth. Based on recent research (verify claims, revision and artifact rights before reproduction). Shape adopted: a declarative policy file with per-rule rationale,
   as an overlay, not a routing engine.

#### Deterministic int8 routing tier (deferred — gated on mind's `gemv_i8`)

**Decision 2026-08-19 (measured): Q16.16 stays the default router; int8 is a
future edge/batch tier, landed when the mind compiler matures.** Measured on an i7-5930K (12 threads, bare metal):
the Q16.16 MT-gemv score path is p95 ≈0.9 ms (2× under the 2 ms budget) and, on a
fair equal-thread-count comparison, beats numpy+OpenBLAS at p50 and is far lower at
the p95 tail (see `docs/benchmarks.md`) — already best-in-world for a *deterministic*
router, with the full wedge numpy/pytorch cannot offer. Raw int8 flips top-1 on 1.7–3.3%
of queries (mis-routes), so it cannot be the default; but a **two-stage exact**
design (int8 coarse-scan → exact Q16.16 rescore of a Δ-bounded candidate set) is
bit-identical top-k (recall@16 = 100% on 3,000 queries) and keeps the wedge.

Why deferred, not dropped: the memory lever is real (int8 catalog ≈ 4.6 MB vs the
36.6 MB Q16.16-i64 read; L3-resident), but a *scalar* `.mind` int8 gemv is ~2.4×
slower than the live path — the win needs a **SIMD int8 gemv**. mind already has
the int8 SIMD emitter (`emit_i8_microkernel_vnni` / VPDPBUSD / vpmaddwd, used by
`det.igemm`); the delta is a `__mind_blas_gemv_i8` tier applying it to the matvec
shape (component: mind-blas / mind-det-gemm), plus a catalog-v3 int8 format. **Gate:
lands only when that intrinsic ships in the mind compiler, byte-identity-canary'd,
and the two-stage rescore is proven exact.** Value: edge/memory-constrained
deployment (8× smaller resident catalog) and batch/high-QPS routing (where int8
GEMM already beats OpenBLAS f32 2.02× byte-exact). Single-query routing does not
benefit — Q16.16 remains default there.

## Phase 3 — Ecosystem (target: Q3 2027)

**Exit criteria**:

- Skill marketplace adapter — third-party skill libraries can register
  themselves at runtime, mind-nerve incorporates them without retraining the
  base classifier
- Federated routing — multiple mind-nerve instances collaborate across hosts
  with cryptographic evidence chain reconciliation
- mind-mem v4 cognitive-kernel integration so route history becomes a
  first-class memory class

### Federated trust-rating — mind-nerve's slice (design, 2026-06-03, revised)

**Ownership correction (2026-06-03):** the federated trust-rating *system*
— node federation, consent/governance, DRD-derived scoring, Ed25519
signing, Q16.16 aggregation, evidence-chained collective evolution — is an
**OS-level concern and lives in naestro**, next to the
existing agent-governance module. See naestro's roadmap for the full three-leg
design.
too much product in a router.

**What mind-nerve keeps is the thin consumer slice: rating-as-routing-input.**
mind-nerve *reads* the trust score / badge tier that naestro's federation
produces and uses it as a routing signal — prefer higher-tier
skills/agents/MCPs, break ties by node-local fit. mind-nerve does not own
the federation, the consent model, the governance gate, or the scoring
math; it consumes their output.

Boundary (three layers):

| Concern | Home |
|---------|------|
| Federation transport (vclock, conflict log, propose/approve) | **mind-mem v4 (Group D)** — generic primitive |
| Node federation + consent + governance + DRD scoring + badge tiers + Ed25519 + Q16.16 aggregation + collective-evolution gate | **naestro** |
| Rating consumed as a routing signal (tier-preference, tie-break) | **mind-nerve** — this slice |
| Trust-score dashboards / badge distributions / swarm-health views | observability (read/telemetry, on top) |

Dependency arrows: `naestro federation → mind-mem v4 transport` (product
on primitive); `mind-nerve routing → naestro rating output` (router
consumes governance). mind-nerve never reaches into mind-mem internals or
reimplements scoring.

Deferred decision (gated on second consumer): if naestro's use of
mind-mem v4 Group-D transport keeps a clean import boundary, extract the
transport into a standalone domain-agnostic `mind-federation` package both
import. Extract on the second *real* consumer, not the anticipated one; a
leaky boundary is the signal to leave it in mind-mem. Not observability:
federation is a write/consistency layer; observability is the read layer
on top.

Layer note (per-node vs cross-node cost): the federation/rating work is the
*cross-node* half (signed deltas, not re-shipped context). The *per-node*
prefill-explosion half (O(b^d × T), KV-cache eviction) is answered
structurally by a separate deterministic-state runtime — no KV cache by construction, deterministic
carried state via explicit memory slots — not by mind-nerve. Different layer;
mind-nerve neither owns nor needs it. Claim scoped to "that runtime removes the
KV-cache problem by construction" (its empirical Stages A–E are unstarted).
Note: that runtime is the roadmap target, not the live substrate — naestro runs
frontier models today, so the per-node prefill cost is mitigated at the ops/
routing layer for now. The rating signal mind-nerve consumes is substrate-agnostic
and does not depend on that runtime being live.

Sequencing: builds on the existing Phase 3 federated-routing spec
(`spec/federated_routing.md`), gated behind Phase 2 + the typed-edges
composition layer. The CLI surfaces the rating signal in routing; the
federation/scoring it consumes is built in naestro.

**Open decisions (not yet decided):**

1. **Operator CLI ownership.** The federation/observability workstream needs
   an operator control surface (enroll node, view swarm trust, approve rating
   deltas, inspect telemetry). Candidates: a `starga` umbrella CLI, `mind` (rejected — domain-locked
   compiler), or a new CLI of the OS-level governance layer (that layer is API-driven, with no CLI by design).
   Working lean: `starga` as the single umbrella that drives the governance layer's API.
2. **mind-nerve as a CLI.** Working assumption: mind-nerve stays a
   library + daemon + MCP tool, *not* a product CLI (keeps only the small
   `learn`/runtime-dir admin binary). The router takes on no
   operator commands.
3. **Decentralized vs central LLM-model observability.** Lean: decentralized
   signed-telemetry gossip over the mind-mem append-only path (no conflict
   resolution — telemetry is monotonic), aggregated-summaries-only for privacy,
   feeding the trust-rating scorer in the OS-level governance layer. No central collector. This is the
   *input layer* to the rating system, not a separate system.

Build-time framing: these are architecture/ownership decisions, settled before
the federation code is written — not pre-committed here.

### Phase 3 design landables (status: 2026-05-18)

| Item | Status |
|---|---|
| Skill marketplace adapter spec (`spec/skill_marketplace.md`) | **DONE** (design-only) |
| Skill marketplace typed-interface stub (`python/mind_nerve/marketplace.py`) | **DONE** (design-only) |
| Skill marketplace contract tests (`tests/integration/test_marketplace_registration.py`) | **DONE** (design-only) |
| Federated routing spec (`spec/federated_routing.md`) | **DONE** (design-only) |
| Federated routing typed-interface stub (`python/mind_nerve/federation.py`) | **DONE** (design-only) |
| Federated routing contract tests (`tests/integration/test_federation_reconcile.py`) | **DONE** (design-only) |
| mind-mem v4 cognitive-kernel binding spec (`spec/mind_mem_v4_integration.md`) | **DONE** (design-only) |
| Skill marketplace functional ship | **PARTIALLY SHIPPED (2026-08-10)** — the discovery → vetting → install → reindex core is live as `mind-nerve acquire` (curated sources, quarantine, fail-closed static malware scan, license gate, hash-manifested hub install, daemon reindex; `docs/acquisition.md`). What remains gated on Phase 2 is the *signed-provider federation* half (Ed25519-pinned providers, JSON-RPC deltas, `CatalogLoad` attestation) — the `marketplace.py` stubs above. |
| Federated routing functional ship | **BLOCKED** — requires Phase 2 + the typed-edges composition layer |
| mind-mem v4 cognitive-kernel integration functional ship | **BLOCKED** — requires mind-mem v4 |

## Comprehensive Malicious-Code Detection (Phase 3 — design, 2026-06-25)

> Goal: a **very comprehensive security scanner that
> detects malicious code other scanners (Cisco/AV/SAST vendors, etc.) cannot
> understand.** Tracked here because the routing layer is mind-nerve's; the
> heavy detection engine is a separate subsystem (see ownership boundary).

### Honest scoping first

A general malicious-code detector is a **large new subsystem**, not a router
feature. mind-nerve is a deterministic intent→skill classifier (Q16.16,
cross-arch bit-identity, route IDs out — see *Non-goals*). It must not become
a scanner: that would re-fatten the router, the exact mistake the federated
trust-rating §already corrected. So the work splits into two layers with a
clean boundary:

| Concern | Home |
|---------|------|
| **Detection engine** — static + semantic + behavioral analysis of code/artifacts; the actual "understands what AV can't" capability | **new subsystem** (working name `mind-scan`) + the existing security-skill corpus (`analyzing-*`, `detecting-*`, `hunting-*`, `reverse-engineering-*`, hexstrike toolchain) |
| **Routing layer** — recognize a "scan this for malicious code" intent and route to the right analyzer/skill/agent, rank by confidence, chain multi-stage | **mind-nerve** — this slice |

mind-nerve's slice is **routing-to-detection**, not detection. That is the
part that legitimately lives in this repo and belongs on this roadmap.

### The differentiator — why "other scanners can't understand it"

The thesis that makes this worth building (vs. wrapping ClamAV/Semgrep):
signature/rule scanners match *known* patterns. The MIND-ecosystem edge is
**deterministic semantic analysis with a tamper-evident evidence chain** — analyze
the code's actual computed behavior (data-flow, capability use, obfuscation
unfolding) reproducibly and bit-identically across substrates, and emit an
**attested verdict** (request hash → artifact hash → verdict hash into the
evidence envelope). A reproducible, tamper-evident, semantics-level verdict is
something signature engines structurally cannot produce. This reuses the
exact wedge mind-nerve already carries (Q16.16 determinism + attestation),
applied to a detection target instead of a routing target.


### mind-nerve deliverables (the routing slice)

1. **Malicious-intent route class.** Add a first-class intent category for
   "analyze/scan this code or artifact for malicious behavior" so a host CLI
   request routes deterministically to the correct analyzer in the security
   corpus (per-language reverse-engineering skills, behavioral-analysis
   skills, the hexstrike families) rather than a generic match.
2. **Multi-stage detection chaining.** Route a single scan request through an
   ordered analyzer pipeline (triage → static → semantic/behavioral →
   verdict) using the typed-edges composition layer, surfacing each stage's
   route + the calibrated-confidence sidecar (§*Calibrated Routing
   Confidence*) so low-confidence findings escalate to a deeper analyzer.
3. **Verdict-as-routing-input (consumer slice).** mind-nerve *reads* the
   `mind-scan` engine's attested verdict and uses it as a routing/escalation
   signal — exactly the thin-consumer pattern used for naestro's
   trust-rating (mind-nerve consumes the verdict; it does not own the
   detection math or the evidence chain).

### Exit criteria (Phase 3 item)

- A malicious-analysis intent routes bit-identically to the right analyzer on
  x86-CPU and at least one other backend (the routing path, not the engine).
- Multi-stage chain demonstrated end-to-end against a labelled sample set,
  with the confidence sidecar driving escalation.
- The verdict the router consumes is attested (engine-side), and the route
  decision stays **outside** any identity hash (probabilistic verdict must
  never become load-bearing for the deterministic route — same invariant as
  the calibrated-confidence sidecar).

### Status & dependencies

- **Status: design / not started.** Gated behind Phase 2 + the typed-edges
  composition layer (same gate as federated routing).
- **Engine dependency:** the `mind-scan` detection subsystem must exist for
  deliverable 3; until then mind-nerve can ship deliverables 1–2 routing to
  the *existing* security-skill corpus (which is already large and learnable
  into the route table today).
- **Open decision (not yet decided):** does the detection engine live
  as a standalone `mind-scan` repo, inside naestro (it is
  an OS-level safety concern), or as a MIND-compiled analyzer kernel? It is not
  pre-committed. This roadmap entry only commits mind-nerve's
  routing slice.

## Non-goals (now and ever)

- Generative output. mind-nerve emits route IDs and relevance scores, never
  natural language.
- Conversational state. Stateless per call; calling host owns history.
- Tool execution. Routing only; the host calls the chosen tool itself.
- Multi-modal input. Text in, route IDs out. Audio / image routing is a
  separate question handled by separate models (future).
- A general decision engine (ruled 2026-11-06). Every answer, including the typed
  answers and the abstention in "Typed routing answers and a real abstention", is over
  mind-nerve's own route table. Questions whose options the caller writes at call time
  belong to the host's decision layer, which can call mind-nerve for the catalog part.
  Why: the route table is embedded offline and frozen, so caller-written options would
  need a query-time encoder pass per option, a second model contract and a second
  calibration set, none of which the routing gates cover.

## Coordination with sibling repositories

| Repo | Role |
|---|---|
| MIND runtime | Provides the 18-backend lowering matrix mind-nerve compiles against |
| `mind-mem` | v4.1 §7 tool-routing preselector consumes mind-nerve at the MCP layer |
| `MindLLM` | Per-neuron weight attestation discipline applies symmetrically to mind-nerve |
| native-MIND training pipeline | v3.x deterministic fine-tuning path applies to mind-nerve training in Phase 2 |

## Calibrated Routing Confidence (sidecar)

Surface a **calibrated confidence/utility score** on each intent→skill route — a
usable signal for how strongly the selected skill matches intent, beyond the raw
route rank.

- **Outside the deterministic path.** The confidence is a sidecar field on the
  routing result, not an input to the deterministic route table lookup. Route
  selection stays deterministic and reproducible; the confidence rides beside it
  and is **excluded from any identity hash**. A probabilistic estimate must never
  become load-bearing for the deterministic route.
- **Calibrated, not raw.** Report a calibrated score (reliability-curve fit over
  the existing route scoring), not a raw distance, so a caller can threshold on it
  to fall back to a broader catalog or ask for clarification.
- **Use.** Low-confidence routes can defer to a wider search or a clarifying turn
  instead of committing to a weak match.
- **Status:** Planned. Composes over the existing route scoring; no change to the
  deterministic route table.
- **Prior art (2026-07-03):** recent skill-manager tooling surfaces a raw
  match-confidence (e.g. `92% <skill-name>`) on its recommend output — external
  validation that a per-route confidence signal is a real, useful surface. Ours
  goes further (calibrated + excluded from the identity hash); theirs is raw and
  ungoverned. Confirms the direction, adds no new requirement.

## Adaptive Routing Depth (design, 2026-09-03)

Today `route()` spends **the same work on every query**. `_route_native`
(`python/mind_nerve/inference.py:818`) encodes once, scores the full catalog with
one MT-gemv, takes top-k, returns. A trivially unambiguous intent and a genuinely
ambiguous multi-hop one cost identically: ~0.58 ms mean / ~0.97 ms p95 over
11,922 rows x 384 dims. That is fast, but it is *flat* — there is no lever that
spends more on the hard query and less on the easy one.

**The proposal:** make routing depth a function of *decision confidence*, not a
constant. Cheap queries resolve at depth 1. Only queries whose top-1/top-2 score
margin is too narrow to be trusted pay for a second (and at most a third) pass
over a progressively narrowed candidate set.

### The rule must be a deterministic predicate, never a learned router

The load-bearing constraint, and the reason this is not a copy:

- **Exit predicate = Q16.16 integer margin threshold.** Continue iff
  `(score[0] - score[1]) < DELTA_Q16` where `DELTA_Q16` is a compile-time
  constant. Integer comparison on values already in Q16.16 — no float, no clock,
  no learned parameter, no batch statistic.
- **Depth is a pure function of the single query.** `depth(q)` depends only on
  `q` and the frozen catalog. It must NOT depend on what else is being routed,
  the wall clock, thread count, or a percentile over a batch.
- **Bounded.** `MAX_DEPTH = 3`, fixed. Termination is structural, not empirical.
- **Depth is a recorded quantity.** The realized depth, the margin at each exit
  check, and the per-pass candidate-set digest are reported on `RouteResult` and
  are reproducible. Two runs on two substrates agree on the depth as well as the
  answer.

### Why the batch-relative form is inadmissible for us

Recent research on adaptive-depth computation offers two routing forms. The
**better-performing** one selects the top-k items at each step against a
**percentile threshold computed over all scores at that step**. Its own authors
name the consequence: it suffers a **causality violation** and information
leakage, requiring an auxiliary model or regularization loss to approximate at
inference what it saw during training. The per-item alternative — commit each
item to its own depth from its own score, with no cross-item statistic — is free
of that leak and measurably weaker on their benchmark.

Translated to our setting: a percentile threshold makes the depth assigned to one
query a function of the *other queries in the batch*. The same intent routed alone
and routed alongside nine others could take a different path and, at a tie, a
different answer. **That is a determinism break, and it is disqualifying.** It
would silently void the cross-substrate Q16.16 bit-identity contract that the
SHA-256 tie-break in `_tie_key` exists to protect.

So we take the token-choice *shape* (commit each item to its own depth from its
own score, no cross-item statistic) and reject the expert-choice mechanism that
the paper measures as stronger. We accept a possible quality ceiling in exchange
for a property the paper's better variant structurally cannot have. Their
adaptive depth is unauditable and batch-coupled; ours is a recorded, reproducible
integer.

### Relationship to the deferred int8 two-stage tier

These are **orthogonal axes and must not be conflated**:

- The int8 two-stage design (above) varies *precision* within a fixed single
  decision — coarse int8 scan, then exact Q16.16 rescore of a Delta-bounded
  candidate set. It is bit-identical top-k by construction (recall@16 = 100% on
  3,000 queries) and costs the same on every query.
- Adaptive depth varies *how many decisions* a query gets, based on that query's
  own margin. It changes the work profile across queries.

They compose — an int8 coarse pass is the natural depth-1 — but neither
substitutes for the other, and adaptive depth does not depend on the int8 tier
shipping.

### Falsification gate (must pass before any implementation lands)

This earns implementation only if it survives measurement. The honest null
hypothesis is that the flat path is already fast enough and depth adds latency
variance for nothing.

1. **Margin must actually predict error.** Over the existing 3,000-query eval
   set, bucket by top-1/top-2 Q16.16 margin and measure top-1 accuracy per
   bucket. If low-margin queries are not measurably more often wrong, the
   predicate is not a signal and the design is dead — record the negative result
   and stop.
2. **A second pass must actually fix them.** Of the low-margin queries that are
   wrong at depth 1, what fraction does the narrowed second pass repair? If under
   a few percent, the mechanism does not pay.
3. **The p95 gate still holds.** `p95 <= 2.0 ms` on the score path is a hard
   pytest gate. Adaptive depth spends *more* on the tail by construction, which
   is exactly where the budget is tightest. Depth-3 p95 must stay under budget or
   `MAX_DEPTH` drops to 2.
4. **Bit-identity is unchanged.** Same query, same catalog, same answer AND same
   realized depth on x86 and ARM. Any divergence retires the design.

**Status: design, gated on gate 1.** No implementation until the margin/accuracy
correlation is measured. Per the standing rule, a research proposal earns a
roadmap entry only when an audit shows a gap it closes — the gap here (flat cost
per query, no confidence-proportional effort) is real and measured; whether this
mechanism closes it is not yet established.

**Composes with:** the Calibrated Routing Confidence sidecar below — the margin
this design thresholds on is the same quantity that sidecar calibrates. If both
land, calibration informs `DELTA_Q16` selection offline; the runtime predicate
stays a frozen integer constant, and the calibrated score stays excluded from any
identity hash.

**Provenance:** external construction recorded privately in governed memory;
do NOT carry the citation into any public artifact.

## Repo-Stack Fingerprint as a Routing Feature (sidecar input)

Today mind-nerve routes on **intent text only** — it doesn't look at *where the
caller is*. Recent skill-manager tooling reads the repo, detects the stack
(Next/React/Vercel/Cargo/…), and ranks skills by stack fit. That signal is free
to us and we currently ignore it. This is the one genuinely-additive idea from
the recent prior-art scan for this repo (the confidence-score idea we already had;
the format-translator is a hub concern, not a router concern).

- **What:** compute a cheap **repo fingerprint** — presence of `package.json` /
  `Cargo.toml` / `pyproject.toml` / `*.mind` / top import statements — and feed it
  to the router as **additional query features**, sharpening intent→skill routing
  with signal about the caller's environment.
- **Where it sits (invariant-preserving):** the fingerprint is a **sidecar input
  to scoring**, mirroring the Calibrated Routing Confidence sidecar above. It
  **must not** become a load-bearing key in the deterministic route-table lookup
  and **must be excluded from any identity hash** — a probabilistic environment
  estimate never makes the deterministic route non-reproducible. Same fingerprint
  in → same features in → same deterministic route out.
- **Governance boundary:** unlike the external tooling (which pairs stack-detection
  with ungoverned multi-source install), this stays pure routing over the **governed
  local table + first-party trust root**. No aggregator, no deploy target, no
  second router — those are deliberately separate federation layers (hub deploys,
  SkillsMP discovers, mind-nerve routes).
- **Composes with confidence:** the fingerprint sharpens the ranking; the
  calibrated-confidence sidecar then lets the caller threshold on the sharpened
  margin (route confidently vs. offer a shortlist vs. clarify).
- **Status:** Planned. Self-contained, no new dependency; a cheap fingerprint
  pass feeding existing route scoring. First step: confirm the router exposes a
  score the fingerprint features can modulate (the confidence sidecar above).

## Runtime-Served Workflow Guides (delivery model)

> Prior-art shape observed (a public agent-driven CLI that serves versioned
> workflow guides on demand instead of baking a static prompt into the client).
> Idea only, source unnamed — same treatment as the other steal-list entries.

Today the federation has a **surfacing/drift gap**: the hub carries ~1,374 skills
but only ~150 are surfaced by default (alphabetical), and any workflow guidance
baked into a client's static prompt drifts from the installed skill version. The
shape worth adopting: a **thin install stub** (~50 lines) teaches the agent to
*fetch the guide at runtime* (`<cli> skills get <name>`) so **the served content
always matches the installed version** — the CLI serves the guide, not the prompt.

- **Where it sits (invariant-preserving):** this is a **delivery/packaging** concern
  layered *on top of* deterministic routing — mind-nerve still routes intent→skill
  over the governed local table + first-party trust root; the guide-fetch is a
  separate step the router *points at*, never a load-bearing key in the route-table
  lookup and **excluded from any identity hash**. Same intent in → same route out;
  the served guide is versioned by the installed skill, not by the router.
- **Fixes the drift, not the routing:** the router already picks the right skill;
  this makes the *guidance* the sub-agent then reads match the version actually
  installed, closing the "prompt says v2, skill is v3" gap. Complements the
  hub-deploys / SkillsMP-discovers / mind-nerve-routes federation split — this is
  the fourth leg (**served-on-demand**), not a second router.
- **Governance boundary:** the guide comes from the **governed hub** (first-party
  trust root), never an ungoverned aggregator; the stub carries no logic beyond
  "fetch the current guide by name," so there is no second policy surface to audit.
- **Status:** Planned. Self-contained, no new dependency — a stub + a `skills get`
  fetch path over the existing hub. First step: decide whether the guide lives as a
  hub artifact keyed by skill+version, and confirm the stub stays trust-root-scoped.

## Pure-MIND Self-Hosting Migration

> Ecosystem-wide milestone — gated on the `mind` compiler reaching self-host completeness.
> **End state (decision 2026-08-10): NO language other than MIND in
> this repository.** Python, TypeScript, and shell are deleted component by
> component as each MIND replacement is byte-proven against them — the Python
> tree is the migration oracle and survives exactly until each proof lands,
> never longer. Distribution becomes a single native binary per platform
> (guiding constraint #3); the PyPI Python series ends with the `0.3.x`
> line — with the pure-MIND line shipping as binary releases thereafter.

Once the `mind` toolchain self-hosts (the open-core compiler builds itself byte-identically),
this repository's **TypeScript + Python** implementation is migrated to **pure, executing MIND**, so the whole
MIND ecosystem runs on its own deterministic, byte-identical, evidence-carrying toolchain — the
wedge applied to ourselves.

- **Gate:** `mind` self-host keystone complete (see the `mind` roadmap self-host track).
  **Gate status (2026-08-10): MET for the subset mind-nerve needs.** mind v0.10.2
  closed the native-ELF self-host fixed point (keystone 7/7), and mind-nerve's
  inference is Q16.16 — i.e. integer arithmetic, exactly the subset the self-host
  substrate covers. The `std` library now carries the porting surface the
  non-numeric parts need (`net`, `http`, `tls13`/`x509`, `json`, `toml`, `fs`,
  `process`, `reactor`, `cli`).
- **Carry-forward workstream (started 2026-08-10):** the repo's `.mind` tree
  predates the current compiler — the CI-gated kernel surface
  (`mind/{luts,kernels,exports}`) pinned mindc v0.4.4 and failed under 0.10.2
  (cross-module resolution + warnings-as-errors), and `src/*.mind` +
  `tests/unit/*.mind` targeted a dialect no shipping mindc ever accepted
  (documented in `audits/2026-08-10-ci-mirror-audit.md`). Step zero landed the
  same day: the kernel tree is ported to project-mode 0.10.2, CI is re-pinned,
  and `tests/mindc_gate.sh` fails closed on 0-tests-run.
- **Active port program (started 2026-08-10, COMPLETE 2026-08-15):** the 13
  quarantined front-end files (~6,600 lines) ported back in dependency order —
  sha256 / q16_16 / lib, then top_k / tokenizer / chain_log, then runtime_ffi /
  clock, then evidence / model / loader / encoder_kernels / inference — each
  gated on: compiles under 0.10.2 project mode, executing `#[test]` coverage
  wired into the gate with exact-count assertions, and bit-for-bit oracle
  equivalence with the Python reference. **All 13/13 PORTED, 0 blocked** —
  267 executing tests across gate legs 3–15 plus a native-ELF end-to-end
  harness (real ELF, byte oracle vs CPython hashlib). Settled design decisions
  landed as specified: LUTs delegate to the pinned `mind/luts` tables; the host
  contract is `extern "C"` pointer+length out-params; the clock is one
  latency-only extern shim, never in routing math or any hash; the evidence
  chain is always on. Three compiler findings filed upstream (r9 lazy assert
  evaluation, r10 misleading unresolved-ref diagnostics, r11 interpreter
  bounds-check gap).
- **After the core:** CLI (`std/cli`) → daemon (`std/net`+`std/reactor`) →
  MCP stdio server (`std/json`) → hook (compiled binary replacing the Python
  script) → discovery/acquire/security_scan (needs the `std` HTTPS surface:
  `http`+`tls13`+`x509` — the least-proven leg, proven or reported) → the
  TypeScript installer as a compiled MIND binary. Each deletion of a
  Python/TS/shell file happens only after its MIND replacement is byte-proven.
- **Approach:** port via the `mind-migrator` path — to the executable MIND subset, verifying every
  emitted symbol actually runs and reusing `std` primitives; no silent AOT-only stubs.
- **Invariant:** migration preserves behavior and the cross-substrate byte-identity gate — no
  regression in determinism or the tamper-evident evidence chain.
- **Status:** Core .mind surface COMPLETE (2026-08-15) — kernel tree + all 13
  front-end files compile and execute on mindc 0.10.2 under the fail-closed
  gate. Remaining migration legs (CLI → daemon → MCP server → hook →
  discovery/acquire → installer as compiled MIND binaries) sequence behind the
  `std` HTTPS surface proof, per the carry-forward plan above.

## Model catalog boundary + post-install skill rating (design, 2026-08-17)

Two related questions, settled together because the second is only safe once
the first draws a line: **can mind-nerve catalog and select LLM models**, and
**can it rate the artifacts `acquire` installs?**

### The boundary: mind-nerve routes to manifests, never binds seats

**Decision: the model catalog does NOT live in mind-nerve.** Model selection
stays in naestro, which already owns
it, and where provider-concentration limits are already a constitutional rule.

The reason is a property difference, not a preference. mind-nerve's catalog is
**static artifacts on disk** — a SKILL.md, an agent `.md`, an MCP manifest —
each embedded once, offline, into a frozen route table. The router never
executes them; it names one and returns the name. That is exactly why routing
can be socket-free and byte-identical: it is a pure function over a table that
does not move.

A model catalog is the opposite: **live endpoints** with credentials, quotas,
health, latency, cost-per-token, and billing state, none of which are true for
long. A model catalog is only useful if it is *current*, which means it has to
probe. Merge the two and the route table becomes mutable at runtime by network
state — the determinism claim stops holding, not because routing changed, but
because what is routable now depends on whether an API answered.

The seam that composes them without merging:

| Concern | Home |
|---|---|
| Intent → artifact (skills, agents, MCP servers) over a frozen table | **mind-nerve** |
| Model seat selection by live health / quota / cost | **naestro** |
| Route decision + skill-read telemetry | **mind-nerve** hook pair (built) |
| Model-call observability, lineage, replay | **naestro** (event stream) |

mind-nerve *can* route to an MCP server entry, and an MCP server can be a model
gateway — so the router already reaches models by naming a static manifest,
without knowing that model's health. Selection among live seats stays naestro's
call. **mind-nerve says "this intent wants a model gateway"; naestro says "and
today that is seat X, because it is healthy and within quota."**

**Non-goal:** mind-nerve
does not enumerate, health-check, price, or select LLM model endpoints, and does
not hold provider credentials. Adding a second model router here would create
exactly the two-systems-disagreeing failure the federation ownership correction
above (2026-06-03) already ruled against for trust-rating.

**The one model-adjacent thing that IS mind-nerve-shaped:** offline intent
*classification* over model classes — deciding "this query wants a reasoning
model" via the Q16.16 encoder against a frozen label set, deterministically and
without a probe. That is a static classification over a frozen table, i.e. the
thing this router already is. Its output is a **class label handed to naestro to
bind**, never a seat. Worth building only if a caller needs the class decision
to be replayable; it does not justify a catalog.

### Closes open decision 3 (decentralized vs central LLM-model observability)

Open decision 3 in the federated trust-rating section above asks where LLM-model
observability lives. **It is not mind-nerve's, under either answer.** Model
telemetry belongs to naestro's routing-health/lineage surface, feeding the
rating scorer; the decentralized-gossip-vs-central-collector question is a
transport decision inside that layer. mind-nerve's read layer is the route-decision
and skill-read telemetry it already emits. Decisions 1 and 2 remain open.

### Post-install rating: the gap `acquire` actually opens

`acquire` (`python/mind_nerve/acquire.py`) gates on **pre-install** properties:
capped quarantine, security scan, SPDX license gate, hash manifest, and reindex
as `trusted=False`. Every gate inspects the artifact's *contents* before it can
be routed to. Nothing measures what happens *after* install.

That was tolerable with a curated 1,347-skill hub. It is not once the source
registry includes a generic GitHub-search fallback: a user grows a table of
artifacts nobody here has ever reviewed, and the only signal that a bad
acquisition happened is their agent quietly getting worse.

**What already exists — do not rebuild it.** The measurement substrate is
built and shipping:

- `integrations/hook/mind-nerve-hook` emits a `route_decision` record per
  routing event: `query_sha` (never the prompt — privacy contract), the
  `top[]` array with per-route `name`/`score`/`kind`/`path`, `min_score`,
  `top2_ratio`, the raw→deduped→thresholded→kept funnel counts, and latency.
- `integrations/hook/mind-nerve-observe` closes the loop on `PostToolUse`,
  recording whether a projected SKILL.md was subsequently **read**. Joining on
  `generation` pairs each decision with the reads that followed it.
- Both are **opt-in** (`MIND_NERVE_TELEMETRY` empty = disabled) and fail-open.

Injected-vs-read is already the ground-truth signal. What is missing is
everything downstream of it.

**N1 — per-artifact aggregation over existing telemetry.** Roll the
decision/read join up per route ID: times ranked top-K, times projected, times
actually read, score distribution. Read-only over data already emitted; no new
collection, no new hook, no schema change. This is the cheap prerequisite and
it is the whole of the near-term ask.

**N2 — `top2_ratio` as the scale canary.** The hook already computes and logs
the deduped runner-up/leader ratio (deliberately never gating — see
`APPLY_RATIO_GATE`). Track its distribution **as a function of catalog size**.
A drifting ratio as N grows is the early warning that precision is degrading
under an open acquisition path, visible in production before a benchmark run
would catch it. Note the known confound recorded at `top2_ratio`: near-duplicate
skills drive the raw ratio toward 1.0 for catalog-redundancy reasons unrelated
to ranker certainty, which is why dedup precedes the computation and why this is
a *canary*, not a metric.

**N3 — rating + eviction. GATED, and the gate is the point.**

A router that rates its own routes, and then feeds those ratings back into its
own score floor or ranking, holds a **second authority over its own decisions**.
It can then improve its measured accuracy by narrowing what it is willing to
route to — the same failure class as a search loop that optimises a lower bound
by weakening its own judge, and the same class the campaign-config
`forbidden_files` discipline and the single keep/discard-authority
rule exist to prevent.

Constraint, binding on any implementation:

> Ratings derived from routing telemetry are **observed and reported only**.
> They may rank a list for a human and may inform an eviction *proposal*. They
> may not automatically adjust `MIND_NERVE_MIN_SCORE`, reorder ranking, or
> remove a route from the table. Floor changes and evictions are separate,
> explicit, operator-gated acts.

This is written before the mechanism exists, deliberately: the constraint is
cheap now and expensive to retrofit once a feedback path is wired.

**Relationship to trust-rating (above).** N1–N3 are *node-local, behavioural*
signals over artifacts this node installed. They are not the federated
trust-rating system — that is naestro's, and mind-nerve consumes its
output as a routing input. If both ever exist, node-local rating is one possible
*input* to naestro's scorer, never a competing score computed here.

**Prior-art note.** The event-stream/observability architecture belongs to
the orchestration layer; nothing here duplicates it. What is mind-nerve-specific is the
*record shape* (route decision + skill read), which already exists, and the
aggregation and self-rating constraint above, which do not. Rating and eviction
have no established prior art; the self-rating trap is named here.

## Cross-chain evidence anchor — mind-nerve's leg (identity of an *intent→capability route*)

> Cross-repo ecosystem milestone. The composite design lives in the `mind` roadmap
> (Phase 19); this section records only mind-nerve's member contribution.
>
> **Status:** gap identified 2026-08-26 — not scoped, not scheduled.

Six layers of the ecosystem each anchor a different "what survives transformation":
`trace_hash` (artifact, `mind`), routing lineage (decision, Naestro), provenance chain
(belief, mind-mem), I1–I9 and E1–E6 + `spec_hash` (constraint, MIND-Law), **the governed route
table (intent→capability, here)**, and the session evidence log (structural health,
arch-mind). Six roots, zero cross-links — nothing can prove the conjunction *"this
binary, produced by this decision, under these constraints, consistent with these
beliefs, **routed by this rule**, at this structural health."*

**mind-nerve's member is the route digest** — which frozen catalog, which matched rule,
and which model hash mapped the intent to the capability. Guiding constraint 5
(*attestation on every inference*, no opt-out) already emits exactly these fields:
request hash, model hash, result hash, plus the 2026-07-04 additive rationale fields
(matched-rule id, priority, `rationale` string). **The member is a canonicalization of
the existing attestation envelope, not new machinery.**

- [ ] Canonical route-member preimage over `freeze_id` + model hash + matched-rule id.
      No clock, no randomness, no map-iteration order — MIND-Law's evidence-preimage
      discipline applies verbatim.
- [ ] **Absent encoding.** A compile with no routing decision above it must still
      produce a valid anchor with this member explicitly recorded as absent — never
      omitted, never zero-filled.
- [ ] **Re-derivation, not assertion.** The verifier recomputes the member from the
      attestation envelope; a supplied hash accepted on faith reduces the anchor to a
      manifest.
- [ ] Resolve the **catalog-identity seam**: the local governed table (2470 routes) and
      the OSS catalog (`v1.1-oss`, 11,922 items, `freeze_id 1cd130fa…`) are different
      route universes. The member must name *which* — an anchor that cannot distinguish
      them attests nothing about what actually routed.

**Why this member is cheap and worth having.** Constraint 2 (Q16.16 throughout,
cross-arch bit-identity non-negotiable) means the routing score is already reproducible
by construction. Of the six members this is among the least work, and it answers the
question a reviewer actually asks about an agentic system: *why did it reach for that
capability.*

**Firewall (E4, inherited from MIND-Law).** The anchor is an evidence artifact, never a
score. Route-anchor coverage confers no authority — it must not be optimized against,
and a well-anchored route is not thereby a better route. Keep it distinct from the
rationale field: rationale explains *why this route matched*; the anchor records *that
this route was in force*. Merging them turns evidence into a metric.

## Typed routing answers and a real abstention: Choice/Score/Noul instead of one scalar (2026-09-20, Proposed)

**Status: PROPOSED — source audited, mapping to this product NOT audited. Implementation
requires the audit box at the bottom to be closed.**

`mind_nerve_route` today answers every intent the same way: a ranked top-K with one
scalar relevance score per skill. That single shape is asked to carry three different
questions at once — *which* capability, *how well* it fits, and *whether this should
route at all* — and it answers only the first well.

Recent research on decision models for agentic systems splits exactly this surface into
three question types, each with its own return shape: pick one option from a fixed set,
rate the state on a rubric, and judge whether one statement is true. The claim worth
taking is not the taxonomy for its own sake. It is that collapsing three question types
into one scalar makes two distinct failure modes invisible.

### What a typed answer would surface that the scalar hides

**A broken option set reads as a normal answer.** The live route table has a known
defect: ~2419 rows for ~1378 distinct hub skills, roughly 1040 of them a duplicated
`source_path` (a `local` + `starga` pair of the same file). A ranked top-K over a
universe where half the rows are twins still returns a confident-looking list — the
duplication halves effective `top_k` silently. A selection over an explicit option set
makes the option set itself a reviewable input, which is where that defect actually
lives.

**There is no way to say "none of these."** Every call returns a top-K. An intent with
no good match in the hub gets the least-bad skill at some score, and the caller cannot
distinguish "this is the right skill" from "this is the top of a flat distribution."
The prior art's framing: a distribution concentrated on one option means a confident
answer; a flat one means none of the options is a clear winner. That is a computable
signal we currently discard.

### The change

- [ ] **Separate the route question from the abstention question.** Return the ranked
      selection *and* a distinct judgement of whether the intent should route to the hub
      at all. Two questions, two answers, not one score doing double duty.
- [ ] **Return the distribution, not only the argmax.** The shape across candidates is
      the abstention signal; discarding it is what forces the caller to threshold on a
      scalar whose meaning varies by query.
- [ ] **Deduplicate the option set before it is scored, not after.** Gated on the `.npy`
      alignment check — `route_table.npy` is a row-index-aligned `[N,384]` float32
      matrix, and a jsonl-only edit silently corrupts routing. Dedup is a *precondition*
      of this entry, not a side effect of it.
- [ ] **Explicit "no route" as a first-class answer,** with the caller free to proceed
      unrouted. An abstention that the caller cannot act on is a log line, not a gate.

### Firewall

Confidence here is a **routing** signal, never an authority signal. A high-confidence
route is not thereby a *better* route, and route confidence must not be optimized
against or fed back as a quality metric — the same E4 non-causal discipline the
cross-chain anchor section above already applies. Keep it distinct from the rationale
field: rationale explains why a route matched; confidence describes how separated the
candidates were.

### What is NOT taken

The hosted decision model itself. It is a network call to a closed-weight remote
service in the decision path — structurally incompatible with offline operation and
with reproducible routing. The Q16.16 constraint (cross-arch bit-identity,
non-negotiable) is the whole reason routing scores are reproducible today; a remote
probabilistic oracle would be the one non-reproducible node in the table.

Also not taken: a reliability vocabulary whose guarantee is that an answer is a
valid member of the offered set — a schema property, not a correctness property. We can
prove something narrower and harder, and should not borrow a word that overclaims.

### AUDIT STATUS

**Source side: AUDITED 2026-09-20.** The three question types, the returned probability
distribution, the confidence-from-distribution-shape derivation, the 255-option ceiling,
and the "flat distribution means no clear winner" reading were each checked against
primary documentation, not secondary coverage or a screenshot.

**Correction:** not all three primitives return confidence — the boolean-style primitive
returns a bare 0–1 value with no confidence field. Any design that assumes a uniform
confidence return across all three question types is wrong.

**Our side: NOT AUDITED.** Nobody has measured whether `mind_nerve_route` callers would
act differently given an abstention, nor whether the duplicate-row defect actually
changes returned rankings in practice (it is a structural argument, not a measurement).

**Falsification condition.** If a measurement over real routing traffic shows that
abstention would fire on under ~2% of intents, this entry is not worth the surface area
— the scalar is adequate and this should be closed as declined, not left Proposed.

## Hierarchical routing over a skill tree, with output restricted to real skill ids (2026-09-24, Proposed)

**Status: PROPOSED. Not audited on our side.**

Routing is a pick-one-leaf-from-a-fixed-catalog problem: score the intent against ~1.3k
hub skills, return the top-K. The catalog is flat. Every intent is scored against every
row, and near-duplicate skills from different families compete directly.

Recent research on structure-aware retrieval showed that routing down a document's
outline (the most specific heading first, then the content under it) beats flat
retrieval over the same content. The same shape applies to the catalog: a skill has a
natural path (`domain > family > skill`), and routing down that path is a cheaper,
more separable decision at each level than one flat top-K.

### The change

- [ ] **Build the tree.** Assign every hub skill a path (`security > web > ffuf`,
  `mind > compiler > ssa`). Derived from existing frontmatter and directory layout where
  possible, hand-assigned only where not. Stored beside the route table, never inside
  the row-aligned `.npy`.
- [ ] **Level-by-level routing, behind a flag.** Score the intent against domain nodes,
  keep the top few, descend, and score leaves only inside the kept subtrees. Same Q16.16
  deterministic scorer at every level. Flag off means today's flat top-K, byte-identical.
- [ ] **Constrained output wherever a model picks the skill.** Any model that chooses
  among routed skills may only emit an id that exists in the table. An invented skill
  name becomes impossible rather than caught afterwards.
- [ ] **Dedup is a prerequisite, not a side effect.** The live table's duplicated
  `source_path` rows (mostly a `local` + `starga` pair pointing at the same file) must be resolved before
  the tree is built; otherwise one skill occupies two leaves. The dedup stays gated on
  the `.npy` row-alignment check.

### Falsification

Replay a labelled set of real routing intents through flat and hierarchical routing.
Keep the tree only if top-1 accuracy improves or holds while scored rows per query fall.
If a wrong domain choice at the first level loses more correct answers than the flat
scorer does, the tree is too lossy; fall back to using it as a boost, or decline.

## Signals, rules, selection: splitting the route decision into layers, and replaying policy changes before they ship (2026-09-28, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction). Ideas only —
> no code, no dependency.

### 1. Three layers instead of one score

Today a route is similarity score → answer. Split it:

- **Signals** state facts about the intent and never decide: top-1 score, margin
  to top-2, detected stack/language, whether the intent touches private data,
  calling client.
- **Rules** decide which skills are *eligible* from those facts (hard
  predicates — e.g. a skill that needs bash is ineligible for a client without
  it; a private-data intent is ineligible for skills that call out).
- **Selection** ranks only the eligible set by similarity.

The confidence sidecar and the narrow-margin second pass (both already on this
roadmap) become signals; client-capability filtering (2026-09-20 entry) becomes
rules. Each plugs in without touching the scoring, and the route answer can
report which rule removed which candidate. Rules filter *around* the vector
search and must not perturb row alignment of the `[N,384]` table.

### 2. Replay a policy change against past traffic before it ships

Before re-learning the table or changing a rule, replay recorded intents (the
existing ~3,000-query eval set plus logged live routes) against the candidate
table and diff the answers against the current one: how many top-1s changed,
which ones, and whether eval accuracy moved. A re-learn that silently changes a
large share of answers is held for review. This is the gate the duplicate-row
dedup needs — it proves the dedup changed only what it meant to change.

### Status

Proposed; nothing built (training freeze). Replay (2) first — it is the safety
net for everything else, including (1). Model/seat routing from the same research
is in naestro's roadmap, not here: mind-nerve routes to manifests,
never binds seats.

## The open catalog: every public skill, agent and MCP server, rated (2026-10-03, Proposed)

> Based on recent research (verify claims, revision and artifact rights before reproduction). Ideas
> only, no code, no dependency.

Today `acquire` pulls from nine curated sources, and the hub holds about 1,400
skills. The public ecosystem is far larger and has no shared index anyone can
trust: registries count installs, a few run scanners, none measure what a skill
does after it is installed. The goal here is the largest catalog of agent
artifacts (skills, agent definitions, MCP servers, plugin bundles), each with a
rating built from separate, evidenced signals. It extends the Phase 0 catalog
plan in `docs/catalog_and_training_plan.md`; it does not replace it.

### 1. Two tables, never merged

- **Route table (exists):** governed hub artifacts only, frozen, byte-identical.
  Unchanged by anything in this entry.
- **Catalog (new):** every artifact found anywhere. Catalog rows are never routed
  to as executable instructions. The most a catalog row can produce is a
  suggestion: "no hub skill fits; catalog item X looks relevant; acquire it?"
  Acquiring still goes through quarantine, the fail-closed scan, the license gate
  and the hash manifest.

### 2. Sources

Added to the existing nine, each a separate, rate-limited adapter:

- A public skills registry with an open search API that returns id, source repo
  and install count.
- The SkillsMP index (currently only a separate CLI here).
- GitHub code search for `filename:SKILL.md`, agent `.md` directories and plugin
  marketplace manifests, then a git-tree lookup per repo to enumerate every
  skill folder.
- MCP registries (already partly covered) and npm / PyPI packages tagged as MCP
  servers or agent skills.

Crawling is polite and slow (days, not one run), honours each source's terms and
rate limits, and runs under the host's admission control.

### 3. What a catalog row holds

Id, source, repo, commit, a **tree hash of the skill folder** (changes when any
file in it changes), name, description, kind, license, install count, stars,
last push, outside scanner verdicts, our own scan verdict, and the date each
field was observed. Full content is stored only for permissively licensed repos;
for everything else, the metadata and a link.

### 4. The rating: separate signals, not one magic number

Each dimension is stored and shown separately, with its source and date:

| Dimension | Source | Notes |
|---|---|---|
| Adoption | installs, stars | Popular is not safe; this never overrides the others |
| Security | our fail-closed scan plus outside scanner verdicts | Ours is the deciding check |
| License | SPDX detection | Unlicensed means "link only" |
| Maintenance | last push, open-issue age, tree-hash churn | |
| Quality | a static check of the SKILL.md (frontmatter, triggers, length, dead references), the same checks our skill-quality tooling runs on our own hub | |
| Observed use | N1 aggregation (times projected vs. actually read) for artifacts we installed | Node-local only |

A summary grade may be shown for humans, computed by a published, versioned
formula over these dimensions. The N3 constraint above applies unchanged: no
rating ever moves the score floor, reorders routing or evicts a route on its
own. Federated, cross-node trust scores remain naestro's; this catalog is
one input to that scorer.

### 5. The self-improvement loop

1. **Gap detection.** A route below the confidence floor, or an abstention, is
   logged as a gap (query hash only, never the prompt).
2. **Catalog search.** Each gap is matched against the catalog. A hit becomes an
   acquire proposal with its rating attached.
3. **Draft when nothing exists.** No hit means the skill-quality tooling drafts a new hub
   skill for the gap.
4. **Upstream drift.** For every acquired skill, the tree hash is re-checked. A
   change upstream triggers a re-scan and an update proposal, never a silent pull.
5. **Better version found.** When a catalog item covers the same intent as a hub
   skill and rates higher, the skill-quality tooling proposes a merge of what the hub
   version is missing.

Every step ends in a proposal. Approval follows naestro's autonomy levels:
crawling and rating run automatically, acquiring asks first, nothing is
published.

### 6. Scope boundary

The catalog is internal. The 2026-06-12 decision (no public skills-DB
surface, on-prem only) still holds; a public catalog would need a
new decision and a terms review of every source.

### 7. Implementation: pure MIND

Non-negotiable 1 applies to the catalog exactly as it does to routing. Every new
piece is `.mind` source compiled by `mindc`:

- **Catalog store, row codec and tree hash** in MIND, reusing the existing
  SHA-256 and loader code in `src/`. Rows serialize canonically, so the same
  crawl input produces a byte-identical catalog on x86 and ARM.
- **Rating** is Q16.16 fixed point, like the scorer. The versioned formula is a
  MIND function with golden vectors; no IEEE-754 on this path either.
- **Gap matching** runs on the native top-K path against catalog embeddings, the
  same kernel the route table uses.
- **Source adapters** parse registry JSON and SKILL.md frontmatter in MIND.
  Network fetch is the one piece MIND cannot do in-tree today: it comes from
  a MIND-native fetch library (itself MIND) once its live-acquisition milestone lands. Until
  then, the crawl does not start; there is no Python crawler to retire later.
- **No new Python.** `python/mind_nerve/acquire.py` is the existing Phase 1
  surface. Its nine sources are ported to the same MIND adapters as part of this
  work, not extended in Python.

### Falsification

Report the share of logged gaps the catalog closes (hit, acquired, then actually
read) after 30 days. If acquired catalog items are read less often than hub
skills at the same score, the rating is not predicting usefulness and the
formula is revised before any expansion.

### Status

Proposed; nothing built. First slice, in MIND: the catalog row codec plus the
tree-hash drift check (no network needed), then the registry adapter once
the MIND-native fetch library can fetch. The bulk crawl waits for admission control. Fetch
and extraction move to that library once its live-acquisition milestone lands,
so every catalog row carries a reproducible extraction record.

---

## Raw-byte student encoder distilled from the shipped encoder (2026-10-23, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed. Nothing built. An architecture audit verdict is required before implementation.

The native encoder tokenizes with the base model's English WordPiece vocabulary (`mind/kernels/wordpiece.mind` over `mind/luts/vocab_wp.mind`). The byte-level BPE in `src/tokenizer.mind` is not on the request path, and it still ships 32 placeholder merges instead of a trained table. The `tokenizer_hash` in the attestation envelope is copied from the weight-file header (`src/loader.mind`), not recomputed from the tokenizer that ran.

Recent research reports that a byte-level student supervised by a token-level teacher can be smaller and stronger than the teacher. A raw-byte encoder has no vocabulary to outgrow. That makes it a candidate for the Phase 2 Tier-1 and Tier-3 multilingual gates, and for tool names and identifiers that a subword vocabulary splits badly.

### Deliverable (all `.mind`, trained by the Phase 2 native-MIND trainer; no Python)

1. Four students with the same layer count, width and training steps, trained on the Phase 1 corpus in the same data order:
   (a) WordPiece input with hard route labels (the matched control);
   (b) byte-level BPE input using the trained merge table from the native BPE trainer, with hard route labels;
   (c) raw UTF-8 bytes 0..255 as token ids, with hard route labels;
   (d) raw bytes with hard labels plus a soft target: the shipped encoder's Q16.16 route-score distribution over the in-batch routes, precomputed by the native path and pinned by hash.
2. The byte input path feeds the existing sliding-window encoder kernels. It has no merge table or vocabulary file.
3. For student (b), the trained merge table from the native BPE trainer replaces the 32 placeholder merges in `src/tokenizer.mind`.
4. Each student's weight file carries the `tokenizer_hash` of the tokenizer it runs: the WordPiece tables, the trained BPE merges, or the identity byte map. The student's loader recomputes that hash and refuses a weight file whose header disagrees.
5. Each student sits behind an off-by-default switch. With the switch off, the binary's output is byte-identical to today.

### Measurement

There are three eval sets:

- the v1.1-oss held-out queries;
- the Tier-1 multilingual sets, once they exist;
- a frozen, hand-labelled identifier and tool-name set (hash recorded).

Each set is scored in aggregate only. Nobody reads eval items one by one.

Reported per student:

- top-1, top-5, top-10, MRR and abstention rate;
- p50 and p95 latency on the baseline runner class;
- peak memory and mean sequence length per query;
- training wall time;
- x86_64 and ARM64 output hashes.

Teacher scores are never computed on an eval query. The trainer refuses any row whose hash is in an eval set.

### Acceptance gate

- A student becomes the default only if it meets all of these on the held-out set:
  - it beats the shipped encoder and both rows of the plain-retrieval baseline under the default-gate rule in the entry "A plain-retrieval baseline beside every routing number";
  - top-5 is at least max(shipped, 96.06%);
  - p95 stays at or below 30 ms (guiding constraint 4);
  - it lowers no other reported metric.
- Student outputs are byte-identical on x86_64 and ARM64 for the bit-identity fixtures.
- Unit tests of the byte path cover multibyte UTF-8, invalid UTF-8, empty input and truncation at the window limit.
- Positive control: with the soft-target weight set to zero, student (d) is byte-identical to student (c) (same seed, same order).
- Mutations that must turn a test red:
  - swap the teacher scores of two routes in the distillation fixture;
  - drop UTF-8 continuation bytes on the multilingual fixture;
  - change one BPE merge without updating the weight-file header (the loader must refuse it);
  - insert one eval-query row into the training set (the contamination check must refuse it).

### Falsification

If neither byte student beats students (a) and (b) on the held-out multilingual and identifier sets with p95 at or below 30 ms, tokenization is not the bottleneck. The switches stay off, and the measurement is recorded beside the shipped numbers.

### Status

Proposed. Nothing built.

- Depends on the Phase 2 native-MIND trainer (Hard prerequisite 2) and the native BPE trainer.
- Through them, it depends on the compiler's pinned i64 division and shift contract and on `mindc test --backend native` for the trainer KATs.
- Tests that read the corpus file need a MIND program able to read a file under `mindc test`.
- Ordered after the plain-retrieval default-gate rule.

An architecture audit verdict is required before implementation.

---

## Risk- and cost-aware routing with abstention (2026-10-23, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed. Nothing built. An architecture audit verdict is required before implementation.

This is mind-nerve's slice of verified engineering delivery.

Agents, tools and MCP servers differ in risk (read-only, writes local files, network, credentials, destructive) and in declared cost class (local and free, metered external call, long-running job). When an intent could go to more than one of them, the route answer must carry that difference, and a weak match must say so instead of presenting a risky route as a confident one.

A route is advice. It never grants permission; the host's authorization layer decides. Requirement contracts, test evidence and release decisions stay with the host's governance layer. Live model seats, quotas and per-token prices stay outside mind-nerve ("mind-nerve routes to manifests, never binds seats").

This entry builds on "Calibrated Routing Confidence", "Typed routing answers and a real abstention" and "Signals, rules, selection" above. It adds no new engine.

### Deliverable (all `.mind`)

1. Two catalog fields per route: a risk class and a declared cost class. The MIND port of the catalog builder derives both from each manifest's declared permissions and declared cost and binds them into the route-table hash. Neither field ever changes a similarity score.
2. Both fields become signals in the signal layer, each used by one rule:
   - a route whose risk class is above the caller's declared risk ceiling is ineligible;
   - a route whose cost class is above the caller's declared cost ceiling is ineligible.
   The answer's `rationale` names the rule that removed the route (guiding constraint 5).
3. The typed abstention judgement is returned beside the ranked eligible list.
   - It is computed from the deterministic score distribution over the eligible set: the top-1 score and its margin to top-2, against a floor fixed before the run.
   - It is never computed from the calibrated confidence sidecar, which stays outside every identity hash.
4. With no ceiling declared, the ranked list is byte-identical to today.
5. Before the rules ship, the policy replay in "Signals, rules, selection" runs them against the recorded intents. It reports how many top-1 answers changed, and which ones.

### Measurement

Measured on the held-out intent set and on a hand-labelled risk-and-cost fixture (hash recorded, scored in aggregate only):

- the share of answers that name a route above either ceiling (target 0);
- abstention precision and recall against hand labels;
- top-1 and top-5 on intents whose gold route is within both ceilings;
- p95 latency.

### Acceptance gate

- Positive controls:
  - a fixture whose top similarity match is a destructive-class route, queried with a read-only ceiling, returns the next eligible route and names the rule;
  - a fixture whose top match is a metered route, queried with a free-only cost ceiling, does the same.
- Mutations that must turn a test red:
  - remove the risk-ceiling check;
  - remove the cost-ceiling check;
  - let the risk class or the cost class change the score;
  - set the abstention floor to zero on the low-margin fixture;
  - omit the rule id from the rationale;
  - change one manifest's risk class without rebuilding the table (hash mismatch).
- Sidecar independence: perturbing the calibration curve must leave the abstention judgement and the ranked list byte-identical. A build that reads the sidecar fails this test.
- With both ceilings off, the ranked list is byte-identical to today over the eval set on x86_64 and ARM64.
- A change that lowers top-1 or top-5 on within-ceiling intents, or raises p95 above 30 ms, is rejected even if it removes risky routes.

### Falsification

If a ceiling removes the gold route on intents whose gold route is labelled within that ceiling, the derived classes disagree with the manifests. They are re-derived and re-checked before the rule ships.

### Status

Proposed. Nothing built.

- The catalog fields are added in the MIND port of the catalog builder, never in the Python catalog-builder.
- Tests that read manifests need a MIND program able to read a file under `mindc test`, or `mindc test --backend native`. Until then they run on in-memory fixtures.

An architecture audit verdict is required before implementation.

## Frontier scientific computation

Status: proposed; not implemented, not release-qualified (2026-10-26).

Scope: multi-day scientific observability, event tracing, cancellation, budget alarms and deterministic handoff.

Acceptance: preserve existing release blockers and ownership. Freeze small published exact symbolic problems before implementation. Require results that a checker distinct from the solver can verify (model agreement is not proof), false-result mutants, deterministic replay, interruption recovery, immutable provenance with exact dependency identities, measured compute cost and reproducible baseline comparisons. No capability claim beyond what is reproduced here.

---

## MIND-writing task routing and measured accuracy (2026-10-28, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed. Nothing built. An architecture audit verdict is required before implementation.

A live probe of the local route table on 2026-10-28 used four MIND-writing intents and is not a measurement. The MIND authoring skill was in the top 5 for three of the four. No compile-check gate skill and no benchmark-track skill exists yet, so neither route can be served. No labelled MIND-writing eval set exists in this repo.

Scope: mind-nerve routes intents. It does not write, compile or grade MIND code. The gate and benchmark skills live in the skill hub and the compiler. Route predictions never grant permission.

### Deliverable (all `.mind`)

1. **Compile-check gate route.** An intent to write, port or edit MIND source routes to the MIND authoring skill and to a compile-check gate skill. The gate skill writes the file, runs the compiler check, fixes the diagnostics, and repeats until the file compiles or its round budget is spent.
   - The gate skill is built first, in the skill hub. This item covers only the route.
   - Recent research finds compiler feedback during generation the most effective lever for languages with little public training code. The router is the only place that can make it the default first step.
2. **Benchmark-track route.** Intents to run, extend or report the MIND benchmark track route to the benchmark-track skill, not to the authoring skill. Running a benchmark and writing code need different tools, and a shared route inflates both.
3. **Eval set.** At least 400 hand-labelled intents covering write, port, fix-diagnostic, project setup, benchmark and non-MIND negatives. At least a quarter of them are negatives.
   - Before any skill description or route text is written, the set is split once into dev and held-out by the low bit of the SHA-256 of each intent text, and the hash of the split file is committed.
   - Skill descriptions, triggers and route text are written and tuned against dev only. Hard negatives are mined from dev only.
   - Held-out is scored only in aggregate. Nobody reads held-out items one by one.
   - No held-out intent, no paraphrase of one, and no phrasing template taken from one enters a skill description, route text, prior, rule or training row.
4. **Eval command.** `mind-nerve eval` in the native binary, written in MIND, reads the eval set and the route table through the existing loader. It reports top-1, top-5, MRR and abstention rate, using the MIND port of the exact-rational eval metrics.
   - It refuses to run unless `MIND_NERVE_RUNTIME_DIR` points at the curated table, because the generic public catalog measures the wrong thing. The refusal exits non-zero and names the variable.
   - Until native routing is the served path (native route parity), the same run also scores the served path through the parity job, and the two results must agree.
   - The result file records the eval-set hash, the split hash, the route-table hash and the `mindc` version.
   - No Python or shell script is added.

### Measurement

Each run reports the following on the full set, dev and held-out:

- top-1, top-5, MRR and abstention rate, per intent class;
- the share of non-MIND intents that place the gate skill in the top 5;
- the v1.1-oss held-out top-1 and top-5 on the same table, so a MIND-specific change cannot quietly lower the general number.

A large gap between dev and held-out is reported as overfitting, never hidden.

### Acceptance gate

- Item 1: on held-out, write, port and edit intents place the gate skill in the top 5 at least 95% of the time. Non-MIND intents place it in the top 5 at most 2% of the time.
- Item 2: on held-out, benchmark intents rank the benchmark-track skill first at least 90% of the time. Writing intents rank it first at most 5% of the time.
- MIND-slice target: on held-out, the MIND slice reaches top-5 of at least 92%, the Phase 1 target in `spec/quality_targets.md`.
  - If it falls short, a work package raises it until it holds, using route text written from dev-split failure patterns and hard negatives mined from dev.
  - The target is not lowered.
- No regression: a change is rejected if it raises the MIND slice while lowering the v1.1-oss held-out top-1 or top-5, or while pushing p95 above 30 ms.
- Positive controls:
  - on a committed 10-intent smoke fixture with the gate skill present, every write intent places the gate skill in the top 5;
  - pointing `MIND_NERVE_RUNTIME_DIR` at the public catalog makes the command refuse with a non-zero exit that names the variable.
- Mutations that must turn a check red:
  - remove the gate-skill row from the fixture table;
  - swap the labels of the benchmark and write intents;
  - change one byte of the eval set (hash mismatch);
  - change one byte of the split file (hash mismatch);
  - compute top-5 as top-6.
- A run in which the router crashed, or scored zero intents, reports "unverified", never a number.

### Falsification

If held-out results for item 1 fall below the bar while dev results clear it by a wide margin, the descriptions are fitted to the dev phrasing. That is reported as overfitting. The descriptions are then rewritten from the general mechanism, not from dev items.

### Status

Proposed. Nothing built.

- Depends on the compile-check gate skill and the benchmark-track skill in the skill hub.
- Depends on the MIND port of the eval metrics.
- Depends on native route parity before the native number alone is reported.
- Unit tests of the eval reader need a MIND program able to read a file under `mindc test`, or `mindc test --backend native`. Until then they run on in-memory fixtures.

An architecture audit verdict is required before implementation.

---

## A plain-retrieval baseline beside every routing number, and a rule that gates defaults on it (2026-10-28, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed; nothing built, and no published number changes.

Recent research reports that plain retrieval over unprocessed text matched or beat most
purpose-built systems on the benchmarks those systems were built for. Our routing numbers have
no such control. Live state, checked 2026-10-28 on origin/main `d0524ba`: the 96.06% top-5
figure (README, `docs/model_card.md`) is the trained encoder on the v1.1-oss held-out eval
queries against 11,922 routes, and `spec/quality_targets.md` cites sentence-transformer
baselines only as public figures that are not directly comparable. No row reports a plain
retriever on the same queries, so a reader cannot tell what training, the per-route prior or
any Phase 2 switch adds over that control. This entry adds the control and a rule that uses it.
The decision rule is the one in the mind-mem roadmap entry "A plain-retrieval baseline beside
every memory number, and a rule that gates defaults on it".

### Deliverables (all `.mind`, tested with `mindc test`)

1. **Two baseline rows, fixed before any run.** (a) Lexical: BM25 over the same route text the
   route table is built from, with k1 and b in one config file, IDF from a pinned Q16.16 table
   and integer term counts. (b) Dense: the untuned base embedding model the encoder is trained
   from, quantized to Q16.16 and run through the same native encoder path, cosine top-K over
   the same route text, with no per-route prior, stride gating, frequency scaling or policy
   overlay. Both rank in the total order (score descending, route id ascending). The config
   hash goes into every result row.
2. **Scored on exactly what we report.** The v1.1-oss held-out eval queries behind the 96.06%
   figure; the MIND-writing intent set from the entry above once it exists; the held-out
   real-traffic set in `docs/catalog_and_training_plan.md` once curated. Top-1, top-5, top-10
   and, where the router abstains, the abstention rate, with the same catalog, the same `top_k`
   and the same route-table hash as the number they sit beside.
3. **Published next to every routing number.** The README Highlights table,
   `docs/model_card.md` and `spec/quality_targets.md` carry both baseline rows from the same
   run, each with its config hash and route-table hash.
4. **Default-gate rule.** No Phase 2 switch (per-route prior, adaptive stride, frequency
   scaling, head drop masks, L1 similarity), new checkpoint or routing mode (hierarchical
   routing, the int8 two-stage tier, a byte-level encoder) becomes a default unless it beats
   both baseline rows on the same queries, catalog and `top_k`.
   - Decision rule: paired per query on "gold route in the top 5". b counts queries the
     candidate gets and the baseline misses, c the reverse. The candidate wins only if the
     one-sided exact binomial probability of at least b successes in n = b + c trials at
     p = 1/2 is below 0.05, decided exactly as 20 · Σ C(n, k) for k = b..n < 2^n in
     multi-limb integer arithmetic. b, c and ties are published. No post-hoc subset, and no
     second attempt on the same queries after a loss.
   - The per-item gates already written in Phase 2 still apply; where one is stricter, the
     stricter one applies.
   - A change that cannot alter the ranked list (attestation and evidence fields, rationale
     strings) is judged on byte-identity of the ranked list over the eval set instead.
   - Failing the rule leaves the switch available and off by default, with the measurement
     recorded.

### Measurement

One result file per run: per-query hit or miss for the candidate and each baseline row, b, c,
the exact tail as numerator and 2^n, the verdict, the config hashes, the eval-set hash, the
route-table hash and the `mindc` version.

### Acceptance gate

- Unit tests cover BM25 term counting and the IDF table lookup on a fixed fixture, the
  tie-break order, the top-k cut, and decision-rule verdicts at, just above and just below the
  threshold for small n and for n = 1,000.
- Baseline rankings and verdicts are byte-identical on x86_64 and ARM64 for the fixture.
- Mutations that must turn a test red: swap b and c; drop the route-id tie-break; replace the
  exact tail with a normal approximation on a case where the two disagree; let the dense
  baseline use the per-route prior.
- Positive controls: the dense baseline with every query cut to its first token must fail the
  rule against the full dense baseline; a baseline compared with itself reports b = c = 0 and
  no win.
- A MIND check over the README, model card and quality-targets tables fails when a routing
  number has no baseline rows from the same run.
- A run in which either side crashed or scored zero queries reports "unverified", never a
  verdict.
- No regression: a change is rejected if it raises the MIND slice while lowering the
  v1.1-oss held-out top-1 or top-5, or while pushing p95 above 30 ms.

### Falsification condition

If the trained encoder does not beat both baseline rows under the rule on the v1.1-oss eval
set, that is published as measured, and a work package raises the code until it holds. The
target is not lowered.

- **Status:** Proposed. Nothing built.
  - Depends on the compiler's `std/bigint` or the in-repo multi-limb interim for the exact binomial arithmetic.
  - Depends on file reads under `mindc test` or on `mindc test --backend native` for tests that read the eval set.
  - Depends on the MIND port of the encoder quantizer.
  An architecture audit verdict is required before implementation.

---

## Stage-by-stage trace for the native routing path (2026-10-28, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed; nothing built.

The bit-identity harness (`tests/bit_identity/`) compares one masked SHA-256 of the final output
frame per fixture. When it fails, it says the backends disagree, not where. Add a trace mode:
for each fixture, each stage of the routing path writes one hash of its ordered output (token
ids, embedding lookup, each encoder layer's output per window, pooling, the route score vector,
the per-route prior when it is on, the top-K list after the SHA-256 tie-break, and the
attestation envelope with the timestamp and architecture fields masked as the harness already
masks them). A `trace-diff` command compares two trace files and prints the first stage that
differs; for an encoder layer it also prints the layer and window index.

- **Why it fits.** Cross-arch bit-identity is guiding constraint 2. A per-stage hash is the
  cheapest way to prove it across machines (a few dozen hashes per fixture instead of tensors)
  and the fastest way to localize a disagreement to the stage a fix is made in. It also serves
  the pure-MIND migration: when a ported leg's final bytes differ from the last build that
  agreed, the trace of the two builds names the first stage that moved.
- **Deliverable (all `.mind`, tested with `mindc test`):** `--trace` on the native router,
  which appends the stage-hash list to stdout as one length-prefixed frame after the output
  frame, in a fixed binary layout. mind-nerve still never writes to the filesystem: the
  runtime FFI has no write primitive by design. The harness redirects the trace frame to a
  file and keeps hashing the output frame only, so its existing gate is unchanged.
  `trace-diff` is a subcommand of the same binary. It reads the two trace files through the
  existing read-file primitive. The CI leg follows the MIND port of the bit-identity harness
  and its ARM64 line; today the harness is `tests/bit_identity/run.sh` plus Python, and CI has
  no ARM64 runner.
- **Measurement:** per fixture, the stage count, the first differing stage or "identical", and
  the trace overhead against the same run with tracing off.
- **Acceptance gate:** one Q16.16 unit added to one weight of encoder layer L is reported by
  `trace-diff` as a layer-L difference and nothing earlier, for at least two values of L; an
  unperturbed build gives an empty diff; positive control: the final masked frame hash also
  differs under the perturbation, and a fixture where it does not is reported as not covering
  that layer. With tracing off, the output frame is byte-identical to a build without the trace
  code and the off path adds no syscall or per-stage work (measured, not assumed). A run in
  which either side crashed or wrote no trace reports "unverified", never an empty diff.
  Mutations that must turn a test red:
  - `trace-diff` reports the last differing stage instead of the first;
  - the envelope mask also masks the result-hash field;
  - two adjacent stages swap places in the trace layout;
  - the trace frame is emitted with tracing off.
  The trace-off byte-identity baseline is a build of the newest commit that has no trace code,
  never HEAD.
- **Falsification:** The stage boundaries are wrong if either of these happens:
  - a perturbation at encoder layer L is reported at any stage other than layer L, on a
    fixture that covers L;
  - fixing the stage the trace names leaves the final-frame difference in place.
  If so, the layout is revised before the CI leg becomes required.
- **Status:** Proposed. Nothing built.
  - Extends the bit-identity harness with no change to its existing gate.
  - Depends on the MIND port of the bit-identity harness with an ARM64 CI line.
  - Unit tests that read trace files need a MIND program able to read a file under
    `mindc test`, or `mindc test --backend native`. Until then they run on in-memory
    buffers.
  An architecture audit verdict is required before implementation.

---

## Quantization gap of the shipped Q16.16 encoder, measured per routing decision (2026-10-29, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed. Nothing built. An architecture audit verdict is required before implementation.

The shipped encoder is trained in floating point and rounded to Q16.16 by the encoder quantizer. Today the gap is reported as cosine and top-5 overlap between the reference and the native path. Nothing reports how many routing decisions the rounding flips, or how close the flipped queries were.

The native-MIND trainer removes the gap by training in the serving arithmetic. Until it passes its cutover gate, every shipped checkpoint carries the gap, so it is measured on each one. Determinism is claimed for the Q16.16 inference path only, never for a reference training run.

### Deliverable (all `.mind`)

1. The MIND port of the overlap bench reports three things per checkpoint:
   - the share of eval queries whose top-1 route differs between the reference and the Q16.16 path;
   - the share whose top-5 set differs;
   - the reference top-1-to-top-2 margin of every flipped query.
2. The model card publishes these numbers beside the accuracy figures for each checkpoint the reference trainer produces, until the native trainer's cutover gate holds.
3. Cross-architecture identity of the Q16.16 path stays with the existing bit-identity harness and its ARM64 line. This item adds no second harness.

### Measurement

Per checkpoint, on the v1.1-oss eval queries (full set, dev and held-out):

- top-1 flip rate and top-5 set-change rate;
- the margin histogram of flipped queries;
- top-1 and top-5 of each path.

### Acceptance gate

- Positive controls:
  - a fixture query with a known small margin is flipped by perturbing one Q16.16 weight, and the bench reports that flip;
  - the reference compared with itself reports zero flips.
- Mutations that must turn a test red:
  - compare top-6 instead of top-5;
  - drop the route-id tie-break;
  - read the dev split where held-out is reported.
- A run that crashed or scored zero queries reports "unverified", never a number.

### Falsification

If the top-1 flip rate is zero on held-out for every checkpoint while top-5 overlap is below 100%, the decision view adds nothing beyond overlap. The item then folds into the overlap bench output.

### Status

Proposed. Nothing built.

- Depends on the MIND ports of the overlap bench and the encoder quantizer.
- File-reading tests need file reads under `mindc test` or `mindc test --backend native`.
- The optimizer choice stays with the native-trainer design and its cutover gate.

An architecture audit verdict is required before implementation.

---

## Optimizer arithmetic for the native Q16.16 trainer: fixed-point Adam against SGD with momentum (2026-10-31, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed; nothing built, and no published number changes.

Phase 2 replaces the external Phase 1 trainer with the native-MIND trainer (`mind-train`), and its exit criteria require reproducibility on identical (corpus, config, seed) tuples. A trainer that runs in the same Q16.16 arithmetic as the inference path needs an optimizer whose state survives that arithmetic, and that choice has not been measured.

Adam keeps a running mean of squared gradients and adds (1 − β2)·g² to it each step. In Q16.16 with round-to-nearest, that increment becomes zero whenever it is below half a unit (2^-17). With the usual β2 = 0.999 this happens for every |g| below about 0.09, and g² alone already vanishes below about 0.003. From then on, epsilon alone sets the step size. Gradients that small are normal late in fine-tuning. SGD with momentum keeps no squared state, so it does not have this failure. This entry measures both optimizers before either becomes the trainer default.

### Deliverables (all `.mind`, tested with `mindc test`)

1. **One optimizer module with two optimizers behind one interface:** SGD with momentum, and Adam with decoupled weight decay.
   - The second moment is held in a declared wider format (Q32.32). This lowers the underflow threshold (to about |g| < 2^-11.5 at β2 = 0.999) but does not remove it, which is why the counters below exist.
   - Bias-correction factors come from committed integer tables indexed by step, never from a runtime power.
   - The square root in the update is an integer square root with a stated rounding rule.
   - Rounding is round-half-even.
   - The per-parameter update and the gradient accumulation run in a fixed order.
   - Weight decay is applied separately from the gradient, at a fixed position relative to the update.
   - If the compiler roadmap's proposed `std::optim` package exists when this is built, the module is written as that package's fixed-point profile rather than a local copy.
2. **Arithmetic counters in every run record, per step:**
   - parameters whose second-moment increment (1 − β2)·g² rounds to zero in the moment format while the gradient is nonzero;
   - saturated updates;
   - clipped gradients.
3. **Matched comparison:** both optimizers train on the frozen training split with the same seed, batch order, step budget and learning-rate schedule. Both are scored on the v1.1-oss held-out eval queries with top-1, top-5, top-10 and MRR.

### Measurement

One run record per optimizer: the four scores, the step count, the counters above, the config hash, the corpus hash and the `mindc` version. Wall time goes to a separate log, so the record itself can be compared byte for byte.

### Acceptance gate

- Known-answer tests: one SGD-momentum step and one Adam step on a four-parameter fixture match an exact rational reference computed by hand, within the stated rounding.
- Two runs give byte-identical run records, and x86_64 and ARM64 give byte-identical run records.
- Mutations that must turn a test red:
  - the second moment stored in Q16.16 instead of the wide format (the underflow counter on a fixture with gradients of 2^-9 goes nonzero);
  - bias correction removed (the known-answer test fails);
  - gradient accumulation order reversed (the byte-identity test fails).
- Positive control: on the 2^-9 fixture, the second-moment increment underflows in Q16.16 and does not underflow in the wide format.
- Decision rule: the trainer default is the optimizer that wins under the paired exact binomial rule of "A plain-retrieval baseline beside every routing number, and a rule that gates defaults on it", on the held-out queries. A tie keeps SGD with momentum, which holds less state. The native trainer becomes the default only if the winner is no worse than the shipped checkpoint on every one of held-out top-1, top-5, top-10 and MRR.
- Fairness: selection uses the training split only, and trainer code contains no eval-set query id, route id or phrasing.

### Falsification condition

- If neither optimizer reaches the shipped checkpoint's held-out top-5 at the step budget, the native trainer stays opt-in, the external reference trainer stays the default as Phase 1 allows, and the gap is published.
- If Adam's underflow counter stays at zero in plain Q16.16 on real gradients, the wide-format requirement is dropped as unneeded.

- **Status:** Proposed. Nothing built. Depends on the Phase 2 native trainer (`mind-train`) computing gradients in MIND, and on two open compiler requests:
  - a MIND program must be able to read the frozen corpus and checkpoint files under `mindc test` and `mindc run`;
  - `mindc test` must run on the native backend, for the cross-arch claim.
  An architecture audit verdict is required before implementation.

---

## Live-call checks against the exact full scan, distinct routes in every top K, and caller trace context (2026-11-16, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed; nothing built, and no published number changes.

The held-out eval figure, the plain-retrieval baseline entry above and the two-stage exactness
proof all run on a fixed query set against a fixed table. None of them looks at a deployed table
on real calls. Two failures can only show up there:

- **Duplicate rows.** A deployed table can hold two rows that point at the same skill file, for
  example after the same skill is learned from two directories. Each duplicate takes a slot, so a
  call asked for `top_k` routes returns fewer distinct skills. A labelled eval set built on a clean
  table cannot see this.
- **Approximate modes on real traffic.** The int8 two-stage tier, hierarchical routing and the
  Phase 2 switches can be exact on the eval set and still differ on the queries a deployment
  actually gets.

### Deliverables (all `.mind`, tested with `mindc test`)

1. **Exact-scan replay.** An offline command reads a sample of route calls that the caller recorded
   (query text, served list, route-table hash). mind-nerve still writes no files; recording is the
   caller's job. For each call it recomputes the exact full scan: every row of the same table, the
   same scoring in Q16.16, the same total order (score descending, route id ascending).
2. **Three numbers per sample, fixed before any run.**
   - Overlap@K between the served list and the exact list, averaged over calls.
   - Distinct routes in the served top K, counted by the skill a row points at, against the `top_k`
     asked for.
   - The chance row: the expected overlap@K of K distinct routes drawn uniformly from the table,
     computed exactly, not sampled.
3. **Same table on both sides.** A call whose recorded table hash differs from the table being
   scanned is reported as "unverified", never as a miss.
4. **Observability only.** The numbers are reported. They never change a ranked list and never gate
   a call.

### Caller trace context

A caller may send a W3C trace id with a route call (a `traceparent` value in the MCP request's
`_meta` object or in the daemon request). mind-nerve validates it and returns it in the response
envelope, outside every attested and hashed field, so the caller can join the route call to its
own trace. A missing or malformed value is dropped, never echoed.

### Measurement

One result file per sample: per call, the overlap, the distinct count, the chance value and the
table hash; the sample totals; the `mindc` version.

### Acceptance gate

- On a fixture table with one skill stored under two rows, a query that ranks both rows in the top
  K reports a distinct count of K - 1. The same fixture without the duplicate reports K.
- With every approximate mode off, the served list and the exact scan agree on every fixture call
  (overlap@K = 1).
- Positive control: a ranking with the score order reversed scores at or below the chance row.
- The chance row equals the exact expectation on the fixtures.
- With and without a trace id, the attested bytes and the ranked list are byte-identical.
  Mutation: include the trace id in a hashed field; the test must go red.
- With no trace id sent, the output frame is byte-identical to a build without this code, and the
  off path adds no per-call work.
- A sample in which no call could be replayed reports "unverified", never a number.

### Falsification condition

If an approximate mode's live overlap@K falls below its eval-set overlap beyond the sample's 95%
interval, the eval set does not represent the deployment, and that mode stays off by default until
the eval set is fixed.

- **Status:** Proposed. Nothing built.
  - Tests that read recorded calls need file reads under `mindc test` or `mindc test --backend native`, as for the entries above. Until then
    they run on in-memory buffers.
  - The trace-context field is a response-envelope field with no hash coverage; its layout needs
    the architecture audit.
  An architecture audit verdict is required before implementation.

## Hidden-gold test for the abstention answer, and a row-order test (2026-11-23, Proposed)

**Owner:** STARGA, Inc.  
**Status:** Proposed; nothing built, and no published number changes.

"Typed routing answers and a real abstention" and "Risk- and cost-aware routing with abstention" above plan a "no route" answer. Both measure it only against hand labels, and the first says its own side is not audited. Hand labels are slow to make, so the set stays small. A caller that applies a fixed score floor today has no number that shows the floor separates "no skill fits" from "a skill fits".

This entry adds a test that needs no new labels. Every held-out intent with a gold route already gives two cases: one where the right skill is in the table, and one where it is not.

### Deliverables (all `.mind`, tested with `mindc test`)

1. **Hidden-gold copies.** For each held-out intent with a gold route, the eval command scores the intent twice: against the full table, and against the same table with every row of the gold skill removed. Rows are removed by the skill file they point at, never by row index, so a duplicate row of the same skill cannot answer in its place. Both copies use the same Q16.16 scoring and the same total order (score descending, route id ascending).
2. **Discrimination number.** For each candidate abstention signal, fixed before the run (the top-1 score, and the margin from top-1 to top-2), the command reports N = 2 x AUC - 1. AUC is the share of pairs in which the copy without its gold skill gets the stronger "no route" signal than a copy with it, with ties counted as half. The count is exact integer arithmetic. N is 0 at chance and 1 when the signal always separates the two cases.
3. **The floor, measured.** At the floor fixed before the run, the command reports how many hidden-gold copies abstain (recall) and how many full-table copies abstain (false abstentions).
4. **Near-miss set.** Hidden-gold copies test a request whose skill is missing. They do not test a request that only looks like a skill's trigger. A small hand-written set does that: 8 categories fixed before the run, at least 20 intents each, for example the same word in another domain, a question about a skill instead of a request for it, a negated request, and a step next to what a skill does but outside it. The gold answer of every near-miss intent is "no route", so the labels are cheap. The command reports N for near-miss intents against full-table copies, and the false-route count at the fixed floor, per category and in total.
5. **Duplicate rows, measured.** The command also removes only one row of each gold skill that has two rows, and counts how often the other row still takes top-1. This turns the duplicate-row argument in the entries above into a number.
6. **Row-order test.** The route table is rebuilt in 12 row orders fixed before the run. The ranked list for every eval intent must be byte-identical by route id in all 12. The command also reports how many ties fall at the top-K cut.
7. **Observability only.** None of these numbers changes a ranked list or gates a call. This extends `mind-nerve eval` from "MIND-writing task routing and measured accuracy" above and adds no new engine.

### Acceptance gate

- Positive control: on a fixture where each gold skill wins by a clear margin, N = 1.
- Chance control: a constant abstention signal gives N = 0 exactly.
- Near-miss control: on a fixture with one near-miss intent that scores above the floor, the false-route count is 1. With the floor raised above its score, the count is 0.
- Mutations that must turn a test red:
  - remove the gold by row index instead of by skill file (a duplicate row survives);
  - count ties as wins;
  - drop the route-id tie-break (the row-order test fails);
  - let the hidden-gold copy read the full table.
  - count a near-miss intent that clears the floor as an abstention.
- When the command is not run, routing output is byte-identical to a build without this code, and the call path does no extra work.

### Falsification condition

If the best candidate signal gives N below 0.5 on the held-out set, the deterministic score distribution cannot tell "no skill fits" from "a skill fits". The abstention entries above then need a different signal before they ship.

- **Status:** Proposed. Nothing built.
  - Needs the eval set and the `mind-nerve eval` command from the entry above.
  - Tests that read the eval set need file reads under `mindc test` or `mindc test --backend native`, as for the entries above. Until then they run on in-memory fixtures.
  An architecture audit verdict is required before implementation.

## Deferred load-aware adaptive routing study (2026-11-28)

Study bounded adaptive computation routing using measured queue load, uncertainty and latency budgets; deterministic tie-break, cancellation and replay. Compare fixed and adaptive routing on public fixtures, with fairness and starvation checks.

Based on recent research (verify claims, revision and artifact rights before reproduction). Status: Proposed; not started. Existing priorities and approval gates are unchanged. No implementation, training, deployment or spend is authorized.

## Deferred neural integrity and adaptation (2026-11-29)

Research deterministic routing integrity diagnostics on public synthetic fixtures: detect anomalous queue and route behavior at the routing layer, measure false alarms and fallback quality; preserve canonical replay and never change model parameters.

Status: Proposed; not started. Documentation only; existing gates are unchanged. No implementation, training, spending or deployment is authorized.

## Research integration ownership — reuse before implementation (2026-11-29)

Own standalone intent preselection and routing scores. Reuse the existing deterministic routing interface, its determinism tests and the evidence replay tests. Host owns execution authorization and resource scheduling; no general orchestrator, model editor or private dependency.

Requirement: reuse existing APIs and qualified contracts; no parallel subsystem. Status: Proposed; not started. Existing gates and priorities are unchanged.

## Deferred study: similarity-based intent preselection (2026-11-29)

Status: Proposed; not started. Documentation only. No implementation, training, spend or deployment is authorized. Existing priorities and approval gates are unchanged. Based on recent research (verify claims, revision and artifact rights before reproduction). This package stays standalone and uses public fixtures only.

Owned work: standalone intent and capability preselection experiments. The caller supplies the similarity scores. This package adds no alignment library and grants no authorization. Tests: deterministic fixtures, abstention, fallback and false routing.

Acceptance: pinned versions and fixtures, independent held-out controls, paired quality/cost/latency results and negative cases, no promotion without existing independent gates; record unsupported and blocked cases explicitly.

## Formal verification research delta (2026-11-30)

Status: Proposed; not started. Existing priorities and acceptance gates prevail.

Proposed generic research: deterministic transport and replay of content-addressed verification tasks and receipts over existing interfaces. Bind job identity, dependency digests, checker version, scope and authorization; enforce idempotence, cancellation and bounded retries. Test partitions, crash recovery, tampering and stale receipts; measure overhead. Worker consensus is not proof.

## Verified native computation and research quality (2026-11-30)

Status: Proposed; not started. Existing priorities, rights, budget and approval gates prevail. No implementation or training is authorized by this entry.

Owned work: Generic standalone capability scoring with held-out calibration, uncertainty, abstention and fallback; no private integrations.

Acceptance: pinned fixtures, independent reference, matched budgets where applicable, negative tests, explicit unsupported outcomes; preserve required license notices and confidentiality. No duplicate subsystem or promotion without existing gates.

## Scoped deterministic candidate generation (2026-12-01)

Bind content-addressed proposal batches to request/session, frozen source snapshot, ordered candidate IDs, schema, seed/profile and deadline. Reuse the existing deterministic transport. Tests cover partial, stale and duplicate batches, ordering, cancellation and exact replay. No authorization or execution.

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

## Post-quantum federation and provider trust migration (2026-12-03)

Status: BACKLOG / NOT_RUN — actionable extension of existing federation, BindingRecord and marketplace provider authentication work. Inventory actual attestation, signed provider registration, discovery and peer trust paths; distinguish proposed and deployed. Adopt versioned authenticated envelopes via existing approved MIND cryptographic interfaces where available, using the exact production ML-DSA-87 AND SLH-DSA-SHAKE-256s profile for qualified artifact/identity signatures subject to owner review. Preserve SHA-256 canonical identities; bind exact schema, payload, nonce, role, peer/provider, tenant, purpose, algorithm and key epoch; authenticate negotiation and prevent downgrade to Ed25519 or single-leg/unsigned acceptance. Historical inspection is separate from production trust. Coordinate transport KEM and session confidentiality with protocol owners; do not duplicate protocol or crypto implementation. Test malformed signatures, swapped/missing legs, unknown/revoked keys, cross-context replay, stale credentials and fallback; measure wire bytes, verification latency and memory. Local CLI: inspect HEAD, implement/reuse, execute/test/debug/independently verify and commit eligible tasks; NOT_RUN is not a blocker. Record prerequisites and continue independent work. Existing security, compiler-first, budget and release gates prevail; no deployment or key rotation authorized.

## Learned routing recommendations (2026-12-03)

Status: BACKLOG / NOT_RUN. Extend existing route selection with bounded, offline-qualified recipient, timing and fan-out proposals conditioned on task and capability. Compare broadcast, sparse and hierarchical routing at matched budgets; measure delivery, congestion, redundant work and task success. Deny unauthorized routes; preserve trust and federation ownership, deterministic fallback and route evidence. Research reference: https://arxiv.org/abs/2611.08615v2; verify rights and reproduce before claims. All new implementation, training infrastructure, tests, verification logic, tooling, adapters and shims must be Pure MIND; absent compiler primitives are explicit prerequisites. Existing authorization, independent qualification and owner gates prevail. No training, spending or deployment authorized.


## Cryptographic agility and evidence continuity (2026-12-05)

Status: BACKLOG / NOT_RUN. Extend existing ownership and interfaces; all new implementation and tests Pure MIND. Existing security and release gates prevail. No production migration authorized.

Extend existing federation/BindingRecord PQC work with authenticated profile and key-epoch migration, provider revocation and historical verification of discovery/registration receipts. Preserve canonical IDs and qualified signature profile; test stale registration, incompatible peer, one failed leg and downgrade refusal. No new cryptographic implementation.


## Machine-native program synthesis and verified evolution (2026-12-05)

Status: proposed / NOT_RUN. Research intake; no implementation or release claim.

Own generic bounded adaptive proposal feedback: record observations, counterexample and candidate identifiers, deterministic replay, uncertainty and independent acceptance/rejection. Separate learning or ranking from authorization and activation; no automatic mutation of runtime or policy. Test stale feedback, drift, cancellation and deterministic state replay.

Worker: inspect HEAD, reconcile existing work, record ADOPT / MERGE / DEFER / REJECT with rationale and prerequisites; preserve active priorities and existing approval gates. Eligible native work Pure MIND; independently verify before promotion. No training, spend, deployment or publication authorized.


## Deterministic epistemic intelligence — EpICL research (2026-12-05)

Status: PROPOSED / NOT_RUN. Reference: https://arxiv.org/abs/2612.04473 ; https://github.com/ElSacho/EpICL . Tabular findings do not establish generalization. Pin source/version and code/data/weight rights separately.

Own generic bounded uncertainty-aware adaptive feedback: distinguish evidence shortage from residual variability under declared model, record posterior reference/calibration scope, select candidate evidence request under explicit budget and independent admission. Test correlated/stale feedback, uncertainty drift, abstention, cancellation and replay; no automatic activation or confidence-as-authority.

Worker: inspect HEAD, reconcile overlapping contracts, record ADOPT / MERGE / DEFER / REJECT with evidence and prerequisites; preserve existing priorities and compiler/security/release gates. Eligible native work Pure MIND; independently verify, test/debug and commit eligible authorized work only. No new training, spending, deployment or publication authorized.


## Adaptive memory routing — Ark research extension (2026-12-05)

Status: BACKLOG / NOT_RUN. Reference: https://arxiv.org/abs/2612.06276 ; https://github.com/goombalab/ark . Pin upstream revision and artifact rights before reuse; reported results are not native results.

Own bounded adaptive retention feedback, not routing kernels: observe recall failures, evidence dependency, novelty and qualified uncertainty, propose quota/retention changes under explicit budgets and independent gates. Record versioned outcomes, stable replay and abstention; test stale/missing feedback, correlated error, oscillation/hysteresis, cancellation and budget exhaustion. No automatic activation, permission changes or inference-time training.

Worker: inspect HEAD, reconcile existing work, record ADOPT / MERGE / DEFER / REJECT with evidence and prerequisites; existing priorities and compiler/security/release gates prevail. Eligible native work Pure MIND; independent oracle and test/debug/verification before promotion. NOT_RUN alone is not a blocker for eligible authorized work. No training, spend, deployment or publication authorized.

## DRFC — Dendritic Resonance Field Computing (2026-12-05)

Status: BACKLOG / NOT_RUN. Source: https://doi.org/10.1038/s41467-026-77929-8 ; reference https://github.com/BICLab/Dendritic-Foundation-Model/tree/ff6d6a3feac0eafd3fb26441087c2e7db6724d8f . Audit rights and scope; independent Pure-MIND work only.

Extend existing ARMR/DEI feedback contracts with bounded compartment-level diagnostics, saturation/starvation and drift signals, deterministic candidate feedback only; no direct live weight/topology mutation or effect authority. Test stale or forged profile and budget violations.

Worker: inspect HEAD and existing contracts; ADOPT/MERGE/DEFER/REJECT with evidence and prerequisites, freeze fixtures, independently verify eligible authorized work, test/debug and commit. Existing priorities, compiler, security, architecture and release gates prevail. No training, spend, deployment or publication authorized; no claimed upstream performance transfer.
