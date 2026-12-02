# Roadmap entries of 2026-12-01: compact layout, parallel kernels and device records

Status: Proposed; implementation and validation pending.

Documentation only. No code of this section exists. No performance claim. Based on recent research. Existing priorities, release gates and approval gates do not change. Each entry follows an entry of the compiler roadmap and waits for it.

Shared acceptance: each entry names its fixtures, its expected result and one planted defect before any code exists. A gate that never failed is not known to work. So each gate has a positive control and a negative control. A changed result byte fails the check. No address and no clock value enters a hash. The target is the same SHA-256 on CPU, GPU, TPU and NPU. This package holds run records for CPU only. GPU, TPU and NPU stay UNVERIFIED, and no entry claims them.

Scope limit: no entry changes a shipped byte format, a magic number, a version number, a published digest or the C interface version. No entry adds a dependency on a private component.

## Loader parity with the standard image check (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Verified in-place image load (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the catalog loader and the weight loader run beside the standard-library image check on the same files. Both formats keep their bytes, magic numbers and versions. The loaded catalog becomes a read-only view over the checked bytes. If the check cannot describe a shipped layout, the loader of that layout stays. It then takes only the shared negative cases and the checked byte cursor of the standard library. After one release of equal results, each loader that the check can describe calls the check. The hash check of the catalog stays with the loader. The image check proves structure only.

Acceptance: both paths accept and refuse the same files of the fixture set. The fixture set holds the shipped catalogs. It also holds one planted bad file for each refusal class of the loader and for each shared negative class that applies. A class that does not apply to a shipped layout is listed with its reason. A mutant of the check that drops one gate fails a test. The loaded bytes have the same SHA-256 on CPU, GPU, TPU and NPU.

## Threaded kernels under the parallel value rule (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Value-deterministic parallel loops on native threads (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the threaded score kernel, and any later threaded kernel of this package, follow the parallel value rule of the compiler roadmap. The cut of work depends on the data length only. The worker count is an input and changes time only. No environment value and no hardware probe enters a result. A worker writes only its own rows. A worker has zero stops. If a stop can occur, all workers finish and the stop of the lowest row index is the result. This package has no float reduction in the inference path, so no float tree applies.

Acceptance: the score bytes are equal for 1, 2, 3, 4, the logical processor count and a count above the row count. A run with injected delays gives the same bytes. A fold in completion order fails the test (positive control). The score stream has the same SHA-256 on CPU, GPU, TPU and NPU. A device kernel uses no host thread.

## Q16.16 vectors as a number-table control (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "One normative table of integer, conversion and evaluation-order results (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the Q16.16 vectors of the numeric specification and of the unit tests become consumer vectors of the number table of the compiler. An index names the cell of each vector group. The cells are multiply, saturation, saturating divide, arithmetic shift of negative values, byte load with sign extension and the dequantization formula as shipped. Published digests of this package do not move. A cell change that would move a digest needs a new numeric version and a separate review.

Acceptance: each vector gives the same result on each compiler path that the table lists, on x86-64 and AArch64. Zero cells disagree. One planted wrong expected byte turns exactly its cell red. Each row has the same SHA-256 on CPU, GPU, TPU and NPU.

## Benchmarks on the measurement controls (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Measurement controls for performance gates (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the benchmark documentation and the benchmark programs of this package take four measurement controls. A run of one image against itself gives the noise band. A new binary gets two discarded runs, and the time is the best run. Each program runs on the native path and on the MLIR path. All baselines come from one session. Each row states its statistic, its sample count, its discarded runs and its control band. The report lists by name each row that it leaves out.

Acceptance: a control of one image against itself gives an interval that contains 1.00. A planted slow-down fails the gate. A rate above the physical limit of the host fails the harness. No performance claim comes from a run with a failed control. Each timed row prints the SHA-256 of its output, and a row with a different hash is void.

## Loader and scanner helpers become standard-library calls (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Shared leaf modules of the standard library (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the byte readers of the loader use the checked cursor of the standard library. The JSON scanner of the native MCP server uses the streaming JSON reader. The UTF-8 validator of the loader uses the one shared decoder. A function that compares secrets in constant time stays local. The framing bytes of the MCP server stay equal to the golden transcript. A table lists each helper and its replacement, or the reason that it stays.

Acceptance: the loader tests and the golden transcript give equal output bytes before and after each replacement. Malformed JSON inputs give the same refusal bytes as before. One planted overlong UTF-8 sequence that the shared decoder accepts fails the UTF-8 test. The count of private helpers falls and never rises.

## Handle interface lifecycle (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Export lifecycle for native libraries (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the handle interface of the C export obeys the lifecycle rules of the compiler roadmap. A table lists the states created, in use and freed. It lists the refusals for a second free, a call after free and a call from a second thread on one handle. It also lists a catalog that changes at the same address and a weight blob that is freed early. Each row says if the interface refuses it today. A new refusal that changes a return value needs a new interface version and a note.

Acceptance: lifecycle tests call the exports in sequence. A first start and a clean restart give the same score hash. Each refusal row has a fixture and a fixed status. A planted missing guard fails its fixture. The score hash after a restart is the same SHA-256 on CPU, GPU, TPU and NPU.

## Bit-identity corpus as device records (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Determinism and optimizer gate pack (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the fixtures and the expected hashes of the bit-identity suite become a table of records. A record holds the case, the substrate, the state, the hash, the compiler version and the binary hash. The state is RECORD or UNVERIFIED. The clock field and the architecture field stay masked, and the table keeps the architecture value in its own column. This package holds records for CPU only. The rows for GPU, TPU and NPU are UNVERIFIED and hold no hash. No run on another path is named as one of the three.

Acceptance: each CPU record equals its expected hash. A changed expected byte turns its row red. A device row with a hash and no run identity is refused. The hash of each case is the same SHA-256 on CPU, GPU, TPU and NPU. A substrate with no run record counts as unverified.
