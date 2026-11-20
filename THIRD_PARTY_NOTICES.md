# Source attribution

This repository contains research code from multiple sources. Existing copyright headers, licenses and attribution files are retained. There is no new blanket license applied to the combined repository.

| Component | Upstream | Included notices |
| --- | --- | --- |
| MultiModalNVS and custom RGB/LiDAR code | https://github.com/importAmir/MultiModalNVS | `project/README.md`, source headers, provenance records |
| GEN3C / Cosmos code | https://github.com/nv-tlabs/GEN3C | `project/GEN3C/LICENSE`, `project/GEN3C/ATTRIBUTIONS.md`, source headers |
| Depth Anything V2 source | https://github.com/DepthAnything/Depth-Anything-V2 | `project/Depth-Estimation/Depth-Anything-V2/LICENSE`, source headers |

The project snapshot includes local modifications used in the recorded experiment. It is not a pristine upstream release. `provenance/remote-source-files.json` records the source files and hashes; `provenance/adaptations.json` records local packaging changes. Repository-specific changes are recorded in Git history and `provenance/repository-layout.json`.

The original auxiliary `monocular_depth_estimation.py` contained an indentation error. Its original bytes are preserved under `provenance/originals/`, and the packaged copy fixes only that indentation. The historical trainer files are retained as exported.

The upstream `.gitmodules` and `.gitignore` files are archived in `provenance/upstream-metadata/`. Third-party Python runtime source is vendored in this repository; these are not active Git submodules. Nested `git rev-parse` values in the export report can resolve to the enclosing MMNVS repository and must not be treated as independently verified upstream submodule revisions.

Model weights and datasets are not included. Their source access conditions and licenses must be checked separately before redistribution. The absence of a top-level license in the exported MultiModalNVS working tree should not be interpreted as a grant to publicly relicense the entire combined project.
