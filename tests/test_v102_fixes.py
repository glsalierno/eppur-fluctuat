"""Regression tests for v1.0.2 pre-promotion fixes."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml


def _canonical_smiles(smi: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"Invalid SMILES: {smi!r}"
    return Chem.MolToSmiles(mol, canonical=True)


def test_demo_ligands_csv_valid_and_unified(repo_root: Path) -> None:
    """Both demo ligand CSVs have valid RDKit SMILES, no placeholder/duplicate CAS, and match."""
    pytest.importorskip("rdkit")
    v2_path = repo_root / "examples/ache_demo/AChE_screening_v2/ligands.csv"
    qsar_path = repo_root / "examples/ache_demo/AChE_QSAR_Pipeline/data/ligands.csv"

    with open(v2_path, encoding="utf-8") as f:
        v2_rows = list(csv.DictReader(f))
    with open(qsar_path, encoding="utf-8") as f:
        qsar_rows = list(csv.DictReader(f))

    assert len(v2_rows) == 26
    assert len(qsar_rows) == 26

    cas_re = re.compile(r"^\d{2,7}-\d{2}-\d$")
    v2_map = {}
    seen_cas: set[str] = set()
    for row in v2_rows:
        name = row["name"].strip()
        cas = row["cas"].strip()
        canon = _canonical_smiles(row["smiles"].strip())
        assert cas != "000-00-0", f"Placeholder CAS in {name}"
        if cas:
            assert cas_re.match(cas), f"Malformed CAS {cas!r} for {name}"
            assert cas not in seen_cas, f"Duplicate CAS {cas!r} for {name}"
            seen_cas.add(cas)
        v2_map[name] = (cas, canon)

    qsar_map = {}
    for row in qsar_rows:
        name = row["name"].strip()
        cas = row["cas"].strip()
        canon = _canonical_smiles(row["smiles"].strip())
        qsar_map[name] = (cas, canon)

    assert v2_map == qsar_map, "AChE_screening_v2 and AChE_QSAR_Pipeline ligands.csv must be unified"


def test_demo_config_centers_on_e20(repo_root: Path) -> None:
    cfg_path = repo_root / "examples/ache_demo/config_ache_4ey7.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["protein"]["reference_ligand_resname"] == "E20"
    assert cfg["protein"]["chain"] == "A"


def test_norm_name_underscore_space_and_unmatched_warning(
    tmp_project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import build_qsar

    assert build_qsar.norm_name("Triphenyl_phosphate") == "Triphenyl phosphate"
    assert build_qsar.norm_key("Triphenyl_phosphate") == build_qsar.norm_key("Triphenyl phosphate")

    inp = tmp_project / "workspace" / "inputs"
    out = tmp_project / "workspace" / "outputs"
    pd.DataFrame(
        [
            {"name": "Triphenyl_phosphate", "smiles": "O=P(Oc1ccccc1)(Oc1ccccc1)Oc1ccccc1"},
            {"name": "Dichlorvos", "smiles": "COP(=O)(OC)OC=C(Cl)Cl"},
            {"name": "Acephate", "smiles": "COP(=O)(NC(C)=O)SC"},
        ]
    ).to_csv(inp / "ligands.csv", index=False)
    pd.DataFrame(
        [
            {"name": "Triphenyl_phosphate", "affinity_kcal_mol": -9.5},
            {"name": "Dichlorvos", "affinity_kcal_mol": -5.2},
            {"name": "Acephate", "affinity_kcal_mol": -4.8},
        ]
    ).to_csv(out / "docking_results.csv", index=False)
    pd.DataFrame(
        [
            {"name": "Triphenyl phosphate", "ic50_nM": 220000.0, "pIC50": 3.66},
            {"name": "Dichlorvos", "ic50_nM": 20.4, "pIC50": 7.69},
            {"name": "Acephate", "ic50_nM": 4000.0, "pIC50": 5.40},
            {"name": "Unmatched_Compound_XYZ", "ic50_nM": 100.0, "pIC50": 7.00},
        ]
    ).to_csv(inp / "curated_pIC50.csv", index=False)

    cfg = tmp_project / "config.yaml"
    cfg.write_text(
        """
qsar:
  fallback_to_ranking: true
  fallback_loo_r2_threshold: 0.2
  use_descriptors: [binding_energy]
  min_train_samples: 3
paths:
  ligands: workspace/inputs/ligands.csv
  docking_results: workspace/outputs/docking_results.csv
  computed_features: workspace/outputs/computed_features.csv
  curated_pIC50: workspace/inputs/curated_pIC50.csv
  predictions: workspace/outputs/predictions.csv
  model_dir: workspace/outputs
  loo_table: workspace/outputs/loo_predictions.csv
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["build_qsar.py", "--config", str(cfg)])
    build_qsar.main()
    captured = capsys.readouterr()

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_train"] == 3, "Triphenyl phosphate must match Triphenyl_phosphate"
    assert "Unmatched Compound XYZ" in captured.err


def test_deterministic_rdkit_3d_pdbqt(tmp_path: Path) -> None:
    pytest.importorskip("rdkit")
    from docking_common import has_ligand_pdbqt_backend, smiles_to_pdbqt

    if not has_ligand_pdbqt_backend():
        pytest.skip("Neither meeko nor obabel installed")

    smi = "O=P(Oc1ccccc1)(Oc1ccccc1)Oc1ccccc1"
    p1 = tmp_path / "run1.pdbqt"
    p2 = tmp_path / "run2.pdbqt"
    smiles_to_pdbqt(smi, p1, seed=42)
    smiles_to_pdbqt(smi, p2, seed=42)
    assert p1.read_bytes() == p2.read_bytes(), "Seeded RDKit 3D PDBQT prep must be byte-identical"


def test_compute_heavy_atom_rmsd_identity_and_shift(repo_root: Path) -> None:
    pytest.importorskip("rdkit")
    from verify_redocking import DONEPEZIL_SMILES, compute_heavy_atom_rmsd, extract_residue_pdb_block

    pdb_path = repo_root / "examples/ache_demo/AChE_screening_v2/4EY7.pdb"
    ref_pdb = extract_residue_pdb_block(pdb_path, "A", "E20")
    assert compute_heavy_atom_rmsd(ref_pdb, ref_pdb, DONEPEZIL_SMILES) == pytest.approx(0.0, abs=1e-4)

    # Translate x coordinates by +2.0 A -> in-place RMSD must equal 2.0 A
    shifted_lines = []
    for line in ref_pdb.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = float(line[30:38]) + 2.0
            shifted_lines.append(f"{line[:30]}{x:8.3f}{line[38:]}")
        else:
            shifted_lines.append(line)
    shifted_pdb = "\n".join(shifted_lines) + "\n"
    assert compute_heavy_atom_rmsd(ref_pdb, shifted_pdb, DONEPEZIL_SMILES) == pytest.approx(2.0, abs=1e-3)


def test_donepezil_e20_redocking_rmsd_below_2a(repo_root: Path) -> None:
    pytest.importorskip("vina")
    pytest.importorskip("rdkit")
    if importlib.util.find_spec("meeko") is None:
        pytest.skip("meeko not installed")
    from verify_redocking import redock_reference_ligand

    res = redock_reference_ligand(
        repo_root / "examples/ache_demo/AChE_screening_v2/4EY7.pdb",
        repo_root / "examples/ache_demo/AChE_screening_v2/receptor.pdbqt",
        resname="E20",
        chain_id="A",
        seed=42,
        exhaustiveness=8,
        cpu=2,
    )
    assert res["passed"] is True
    assert res["rmsd_angstrom"] < 2.0


def test_metadata_versions_and_citations(repo_root: Path) -> None:
    import eppur_fluctuat

    assert eppur_fluctuat.__version__ == "1.0.2"
    pyproj = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.2"' in pyproj
    cff = yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))
    assert str(cff["version"]) == "1.0.2"
    assert cff["authors"][0]["orcid"] == "https://orcid.org/0000-0002-2903-0575"
    assert cff["identifiers"][0]["value"] == "10.5281/zenodo.25577443"


def test_report_renders_top_ranked_ligand_inside_receptor(
    tmp_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("py3Dmol")
    import generate_report

    out = tmp_project / "workspace" / "outputs"
    docked = out / "docked"
    docked.mkdir(parents=True, exist_ok=True)

    # Alphabetically first is Acephate (-4.8), but top-ranked by BE is DOPO-HQ (-10.4)
    atom_line = "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C\n"
    (docked / "Acephate_best.pdbqt").write_text("MODEL 1\n" + atom_line + "ENDMDL\n", encoding="utf-8")
    (docked / "DOPO-HQ_best.pdbqt").write_text("MODEL 1\n" + atom_line + "ENDMDL\n", encoding="utf-8")
    (out / "receptor_clean.pdb").write_text(
        "ATOM      1  CA  ALA A   1       1.500   2.000   3.000  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "name": "Acephate",
                "binding_energy_kcal_mol": -4.8,
                "pIC50_exp": float("nan"),
                "pIC50_pred": float("nan"),
                "prediction_source": "fallback_ranking",
            },
            {
                "name": "DOPO-HQ",
                "binding_energy_kcal_mol": -10.4,
                "pIC50_exp": float("nan"),
                "pIC50_pred": float("nan"),
                "prediction_source": "fallback_ranking",
            },
        ]
    ).to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({"fallback_ranking": True}), encoding="utf-8")
    (out / "plot_data.json").write_text(json.dumps({"loo": [], "fallback": True}), encoding="utf-8")

    cfg = tmp_project / "config.yaml"
    cfg.write_text(
        """
project:
  name: test
  report_title: test report
paths:
  predictions: workspace/outputs/predictions.csv
  model_dir: workspace/outputs
  report_html: workspace/outputs/qsar_report.html
  plot_scatter: workspace/outputs/model_performance.png
  plot_importance: workspace/outputs/feature_importance.png
  plot_be_vs_pic50: workspace/outputs/be_vs_pic50.png
  loo_table: workspace/outputs/loo_predictions.csv
  receptor_clean: workspace/outputs/receptor_clean.pdb
  pose_glob: workspace/outputs/docked/*_best.pdbqt
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["generate_report.py", "--config", str(cfg)])
    generate_report.main()

    page = (out / "qsar_report.html").read_text(encoding="utf-8")
    assert "Top-ranked pose: DOPO-HQ_best.pdbqt inside receptor_clean.pdb binding pocket." in page
    assert "Acephate_best.pdbqt" not in page
    assert '"cartoon"' in page
    assert '"greenCarbon"' in page
    assert '<script data-vendor="3Dmol.js">' in page
