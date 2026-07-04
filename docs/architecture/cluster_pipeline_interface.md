# Cluster & MSA Backend Abstraction Proposal

_Last updated: 2025-10-07_

## Background
The structural feature pipeline currently assumes a fixed toolchain:
1. Pre-clustering using heuristics embedded in AptamerRunner workflows.
2. Structure-aware clustering driven by AptamerRunner.
3. LocARNA-derived MSA generation feeding the `StructFeaturePipeline` cache.

Phase G asks for a modular design where the following tools can be combined interchangeably:

- **Step (1)** Sequence-similarity pre-clustering: MMseqs2 `easy-linclust`, Complet+, FASTAptamerR, MAFFT `--treeout`.
- **Step (2)** Structure-aware clustering: AptamerRunner, GraphClust2, RNAscClust (+ LocARNA).
- **Step (3)** Structure-aware MSA: LocARNA / MLocARNA, MAFFT `--xinsi`, LinearSankoff / LinearTurboFold.

## Goals
- Provide a unified configuration/CLI interface to select any combination of the above tools.
- Maintain reproducible artifacts (`FeatureRecord`, manifests, logs) regardless of backend.
- Ensure each backend can expose capabilities (e.g. supports consensus energy, requires Docker) to allow validation before execution.
- Enable smoke tests on toy datasets and minimal subsets of RAPT3.

## Proposed Architecture
```
┌──────────────────────────────────────────────────────────────────────┐
│ ClusterMSAPipeline                                                   │
│  ├─ SequenceClusteringBackend (Step 1)                               │
│  ├─ StructureClusteringBackend (Step 2)                              │
│  └─ StructureMSABackend (Step 3)                                     │
└──────────────────────────────────────────────────────────────────────┘
```
Each backend implements a minimal interface returning well-defined artifacts. The orchestrator composes them into a working directory layout consumed by `StructFeaturePipeline`.

### Common Concepts
- **Backend registry**: Map backend IDs to implementation classes. Defined in `selex_rbm.pipeline.backends` (new module).
- **Backend descriptor**: dataclass describing required binaries, Docker images, configuration knobs, supported features.
- **Execution context**: includes input FASTA path(s), sequence context, temporary directories, resource hints (threads, GPU availability).

### Step (1) Interface
```python
class SequenceClusteringBackend(Protocol):
    id: ClassVar[str]
    descriptor: BackendDescriptor

    def run(
        self,
        inputs: SequenceClusteringInput,
        context: ExecutionContext,
    ) -> SequenceClusteringResult:
        ...
```
Where:
- `SequenceClusteringInput` contains raw FASTA paths, optional fixed regions, and preprocessing hints.
- `SequenceClusteringResult` exposes `clusters` (mapping sequence → cluster ID), optional representatives, and quality metrics.

**Backend specifics**
- **MMseqs2**: wrapper executes `mmseqs easy-linclust`, writes TSV, converts to JSON manifest.
- **Complet+**: expects CSV, runs Java JAR, merges with MMseqs2 results.
- **FASTAptamerR**: runs enrichment scripts, returns cluster scores.
- **MAFFT --treeout**: uses guide tree to derive hierarchical clusters.

### Step (2) Interface
```python
class StructureClusteringBackend(Protocol):
    def run(
        self,
        inputs: StructureClusteringInput,
        context: ExecutionContext,
    ) -> StructureClusteringResult:
        ...
```
`StructureClusteringInput` includes Step (1) clusters + optional dot-bracket/energy metadata.

Backends produce `StructureClusteringResult` with per-cluster consensus structures, alignment hints, and references to intermediate files. Implementations:
- **AptamerRunner** (current default)
- **GraphClust2** (containerized Galaxy workflow)
- **RNAscClust** (requires LocARNA binaries)

### Step (3) Interface
```python
class StructureMSABackend(Protocol):
    def run(
        self,
        inputs: StructureMSAInput,
        context: ExecutionContext,
    ) -> StructureMSAResult:
        ...
```
The result includes MSA FASTA/Stockholm files, consensus structures, energy metrics, and an export method to `FeatureRecord` objects saved into the structural cache.

### Configuration
Extend `StructFeatureConfig` (TOML) with a new `struct_features.toolchain` section:
```toml
[struct_features.toolchain]
sequence_backend = "mmseqs"
structure_backend = "aptamer_runner"
msa_backend = "locarna"
```
Optional backend-specific settings appear under prefixed tables, e.g.:
```toml
[struct_features.toolchain.sequence_backend.mmseqs]
threads = 16
tmp_dir = "./tmp/mmseqs"
```
CLI entry points (planned dedicated runner; currently `scripts/pipeline/run_rapt3_short_pipeline.py` で一部検証) receive `--sequence-backend`, `--structure-backend`, `--msa-backend`, and pass overrides to the orchestrator.

### Artifact Layout
```
artifacts/
  struct_toolchains/
    {dataset}/
      seq_{backend}/clusters.tsv
      struct_{backend}/clusters.json
      msa_{backend}/alignments/
      manifests/
        sequence.json
        structure.json
        msa.json
```
This layout allows caching and re-use across training runs.

### Testing Strategy
1. **Unit tests** for each backend wrapper (mocking subprocess calls).
2. **Integration smoke tests** on toy datasets verifying pipeline composition for at least one combination per step.
3. `scripts/tools/check_toolchain_env.py` updated to validate required binaries/container availability.

### Documentation Updates
- `docs/structural_toolchain_installation.md`: installation steps, config examples.
- Release notes or issue tracker: timeline for backend rollout.
- `docs/structural_toolchain_installation.md`: installation/validation procedure linked with this architecture note.

## Next Steps
- Finalize data models (`SequenceClusteringResult`, etc.) in a shared module.
- Prototype MMseqs2 backend and integrate with existing manifest writer.
- Define smoke-test datasets and add automation in CI.
