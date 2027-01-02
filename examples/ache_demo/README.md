# Acetylcholinesterase (AChE) demo

This folder contains the target-specific Human AChE (PDB **4EY7**) screening and small-data QSAR demo materials:

- `config_ache_4ey7.yaml` — ready-to-run demo configuration centered on co-crystallized donepezil (**`E20`**, chain A).
- `AChE_screening_v2/` — 4EY7 receptor files (`4EY7.pdb`, `4EY7_receptor_clean.pdb`, `receptor.pdbqt`), PubChem-verified 26-compound `ligands.csv`, plus the comparison and report scripts `ache_vina_screening.py`, `compare_ache_vina_alchemi.py`, and `ache_report_viz.py`. Earlier committed docking outputs (poses, interaction-analysis PDBs, top-pose files, and HTML reports) were removed; rerun the demo commands below to regenerate outputs under `outputs/`.
- `AChE_QSAR_Pipeline/` — unified 26-compound `data/ligands.csv`, `data/curated_pIC50.csv`, `data/experimental_manual.csv`, and QSAR scripts.

## Quick run (from repository root)

```bash
python scripts/dock_ligands.py --config examples/ache_demo/config_ache_4ey7.yaml
python scripts/build_qsar.py --config examples/ache_demo/config_ache_4ey7.yaml
python scripts/generate_report.py --config examples/ache_demo/config_ache_4ey7.yaml
python scripts/verify_redocking.py
```

## Data provenance & citations

- **Receptor structure (PDB `4EY7`):** Cheung et al., *J. Med. Chem.* 2012, 55(22), 10282–10286 ([10.1021/jm300871x](https://doi.org/10.1021/jm300871x)).
- **Ligand SMILES & CAS:** All 26 entries in `AChE_screening_v2/ligands.csv` and `AChE_QSAR_Pipeline/data/ligands.csv` are unified and verified against PubChem PUG-REST (RDKit canonical SMILES + InChIKey check). Compounds without an assigned PubChem CAS (`DOPO-HCA` = 3-(6-oxido-6H-dibenzo[c,e][1,2]oxaphosphinin-6-yl)propanoic acid, CID 20662895; `DOPO-NH2` = 2-(6-oxido-6H-dibenzo[c,e][1,2]oxaphosphinin-6-yl)ethan-1-amine, CID 118650881) intentionally leave `cas` blank rather than using duplicate or placeholder numbers.
- **Experimental pIC50 table (`AChE_QSAR_Pipeline/data/curated_pIC50.csv`):** Compiled from `experimental_manual.csv`:

| Compound | CAS | IC50 (nM) | pIC50 | Recorded Source |
|----------|-----|-----------|-------|-----------------|
| Paraoxon-methyl | 950-35-6 | 10.0 | 8.00 | BindingDB (human AChE) |
| Chlorpyrifos | 2921-88-2 | 11.0 | 7.96 | Mortensen 1998 (chlorpyrifos-oxon range 7–15 nM) |
| Dichlorvos | 62-73-7 | 20.4 | 7.69 | SLAS Discovery |
| Profenofos | 41198-08-7 | 350.0 | 6.46 | Das 2006 |
| Acephate | 30560-19-1 | 4000.0 | 5.40 | Das 2006 |
| Triphenyl phosphate | 115-86-6 | 220000.0 | 3.66 | MDPI 2024 (cell-based assay) |

See the main [README](../../README.md) for full pipeline documentation.
