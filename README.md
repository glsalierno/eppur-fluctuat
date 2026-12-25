# eppur-fluctuat

![CI](https://github.com/glsalierno/eppur-fluctuat/actions/workflows/ci.yml/badge.svg)
![Coverage](https://img.shields.io/badge/coverage-pytest--cov-lightgrey)
[![Documentation](https://img.shields.io/badge/docs-mkdocs-blue)](docs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25577443.svg)](https://doi.org/10.5281/zenodo.25577443)
[![Interactive Demo](https://img.shields.io/badge/demo-GitHub%20Pages-brightgreen)](https://glsalierno.github.io/eppur-fluctuat/)

> ⚠️ **Important**: The “GPU acceleration” flag is reserved for future implementation. Docking is currently performed with **CPU-only AutoDock Vina**. The flag has no effect on `scripts/dock_ligands.py`. Optional **NVIDIA ALCHEMI** FIRE2 refinement (`scripts/dock_ligands_alchemi.py`) can use **CUDA** when PyTorch + ALCHEMI are installed—that path is separate from core Vina docking.

**Eppur fluctuat** — “*And yet it moves*” (Galileo). The name evokes thermal motion, binding ensembles, and honest uncertainty: this pipeline ranks poses by docking score and, when you have almost no measurements, falls back to **interpretable binding-energy ranking** instead of overfit ML.

## Repository layout

| Location | Contents |
|----------|----------|
| `scripts/` | Python entry points (`prepare_protein.py`, `dock_ligands.py`, …) |
| `workspace/inputs/` | Receptor PDB, `ligands.csv`, `curated_pIC50.csv` (paths in `config.yaml`) |
| `workspace/outputs/` | Docking CSVs, poses, QSAR artifacts, HTML report |
| `var/logs/` | Short run logs from docking scripts |
| `var/cache/` | Reusable intermediates (e.g. protonated receptor cache) |
| `var/tmp/` | Ephemeral merged complexes / per-ligand scratch |
| `examples/ache_demo/` | AChE demo data and comparison utilities |
| `examples/tutorial.ipynb` | Step-by-step tutorial (install, config, fallback) |
| `docs/` | MkDocs sources |
| `validation/` | Placeholder benchmark script + README |
| `tests/` | Pytest suite (mocked Vina / Open Babel) |

## What it does

- **Receptor prep** — strip waters/hetero, rigid receptor PDBQT for AutoDock Vina.
- **Docking (strategy 1 — baseline)** — `scripts/dock_ligands.py`: Vina only; single seed from `docking.seed`; ranks by best-mode affinity (**CPU**).
- **Docking (strategy 2 — Vina + NVIDIA ALCHEMI)** — `scripts/dock_ligands_alchemi.py`: same Vina search, then merged receptor–ligand complex → **FIRE2** relaxation with the **ALCHEMI Toolkit** demo MLIP (protein atoms frozen, ligand mobile), extract ligand, **Vina rescoring**. Optional **multi-seed** runs (`uncertainty` in `config.yaml`). *The bundled Demo potential is for pipeline/integration testing only.*
- **QSAR (optional)** — small-data OLS with **leave-one-out** validation, optional held-out test names, optional covalent/non-covalent split, and **ranking fallback** when LOO R² is below a threshold.
- **Report** — matplotlib figures + self-contained **HTML** with optional **py3Dmol** pose snippet.

### Pipeline flow (baseline)

```
workspace/inputs/protein.pdb
        │
        ▼
 prepare_protein.py  ──► receptor_clean.pdb , receptor.pdbqt
        │
        ▼
 dock_ligands.py     ──► docking_results.csv , poses/
        │
        ▼
 build_qsar.py       ──► predictions.csv , metrics.json , model.joblib
        │
        ▼
 generate_report.py  ──► qsar_report.html , PNG figures
```

### Fallback mechanism (short)

If `qsar.fallback_to_ranking` is enabled and pooled LOO **R²** \< `qsar.fallback_loo_r2_threshold`, the pipeline **stops emitting OLS pIC50 predictions** and uses **binding-energy ranking** instead (`prediction_source = fallback_ranking`). See [`docs/fallback_mechanism.md`](docs/fallback_mechanism.md).

## Validation

A **placeholder** benchmark (illustrative AChE-related compounds + synthetic predicted values) lives under [`validation/`](validation/). Run:

```bash
pip install -r validation/requirements_validation.txt
python validation/benchmark_ache.py
```

This writes `parity.png`, `errors.png`, and `benchmark_metrics.json` (gitignored). Replace synthetic predictions with real pipeline outputs before citing metrics in papers.

## Quick start (repository root)

```bash
# 1) Environment (recommended)
conda env create -f environment.yml
conda activate eppur-fluctuat

# 2) Run the ready-to-use Human AChE (PDB 4EY7) demo centered on co-crystallized donepezil (E20):
python scripts/dock_ligands.py --config examples/ache_demo/config_ache_4ey7.yaml
python scripts/build_qsar.py --config examples/ache_demo/config_ache_4ey7.yaml
python scripts/generate_report.py --config examples/ache_demo/config_ache_4ey7.yaml

# 3) Verify donepezil (E20) redocking accuracy in 4EY7 (expected heavy-atom RMSD < 2.0 A):
python scripts/verify_redocking.py

# Or run on your own target under workspace/inputs/ (set protein.reference_ligand_resname or pocket_center in config.yaml):
# python scripts/prepare_protein.py && python scripts/dock_ligands.py && python scripts/build_qsar.py && python scripts/generate_report.py
```

### Optional: ALCHEMI docking v2

```bash
pip install -r requirements-alchemi.txt
python scripts/dock_ligands_alchemi.py
```

### AChE demo: baseline vs ALCHEMI + uncertainty

```bash
python examples/ache_demo/AChE_screening_v2/compare_ache_vina_alchemi.py \
  --max-ligands 0 --seeds 3 --exhaustiveness 8 --n-poses 5
```

## Installation

### End users

```bash
pip install -e .
```

Conda remains recommended for RDKit + Open Babel (see `environment.yml`).

Without conda, install Open Babel from pip with `pip install openbabel-wheel` (provides the `obabel` executable used for PDB/PDBQT conversion).

`openmm` is not imported by the pipeline scripts, so it is commented out in `environment.yml` and `requirements.txt`; this keeps the default conda environment smaller, because `openmm` pulls a large CUDA toolkit build on Linux. Uncomment it only if your own scripts need it.

### Developers

```bash
pip install -e ".[dev]"
pip install -r requirements-dev.txt
pre-commit install
```

## Testing and code quality

```bash
PYTHONPATH=scripts pytest tests/ --cov=scripts --cov=eppur_fluctuat --cov-report=term-missing
pre-commit run --all-files
```

## Documentation

Documentation is built with **MkDocs** (Material theme). Sources live in [`docs/`](docs/). Local build:

```bash
pip install mkdocs mkdocs-material
mkdocs serve
```

Hosted docs can be deployed via GitHub Pages (`mkdocs gh-deploy`) when you choose.

## Tutorial

See **[`examples/tutorial.ipynb`](examples/tutorial.ipynb)** for an overview of editable install, CLI steps, and the QSAR fallback idea.

## Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)** (style: Black + Ruff, tests required for new behaviour).

## Citation & Data Provenance

- **Software archive (Zenodo Concept DOI):** [10.5281/zenodo.25577443](https://doi.org/10.5281/zenodo.25577443)
- **Interactive demo (GitHub Pages):** [https://glsalierno.github.io/eppur-fluctuat/](https://glsalierno.github.io/eppur-fluctuat/)
- **Citation metadata:** [`CITATION.cff`](CITATION.cff) · [`.zenodo.json`](.zenodo.json)

```bibtex
@software{salierno_eppur_fluctuat,
  author = {Salierno, Gabriel L.},
  title = {eppur-fluctuat: protein--ligand docking and small-data QSAR},
  version = {1.0.2},
  year = {2026},
  doi = {10.5281/zenodo.25577443},
  url = {https://github.com/glsalierno/eppur-fluctuat},
}
```

### Demo crystal structure & activity data provenance

- **Human AChE crystal structure (PDB `4EY7`):** Cheung, J.; Rudolph, M. J.; Burshteyn, F.; Cassidy, M. S.; Gary, E. N.; Love, J.; Franklin, M. C.; Height, J. J. *Structures of Human Acetylcholinesterase in Complex with Pharmacologically Important Ligands.* **J. Med. Chem.** 2012, *55* (22), 10282–10286. DOI: [10.1021/jm300871x](https://doi.org/10.1021/jm300871x).
- **Curated AChE IC50 / pIC50 table (`examples/ache_demo/AChE_QSAR_Pipeline/data/curated_pIC50.csv`):** Manually compiled from the literature sources documented in `examples/ache_demo/AChE_QSAR_Pipeline/data/experimental_manual.csv` (BindingDB human AChE for paraoxon-methyl; Mortensen 1998 for chlorpyrifos/oxon; SLAS Discovery for dichlorvos; Das 2006 for profenofos and acephate; MDPI 2024 cell-based assay for triphenyl phosphate).
- **Demo ligand SMILES & CAS:** Verified against PubChem PUG-REST (RDKit canonical SMILES and InChIKey cross-check) across both `examples/ache_demo/AChE_screening_v2/ligands.csv` and `examples/ache_demo/AChE_QSAR_Pipeline/data/ligands.csv`.

## Known limitations

- **No GPU Vina** — `docking.gpu` does not accelerate AutoDock Vina; docking is CPU-bound unless you adopt a future backend.
- **Small-data QSAR** — univariate OLS + LOO; intended for transparency, not maximum accuracy on large sets.
- **Open Babel / RDKit required** for production docking and cheminformatics (tests mock these).
- **ALCHEMI demo potential** is not a validated binding model—swap MLIPs for publication-quality refinement.

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).
