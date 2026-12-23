"""Regression tests for clean-room playability fixes (pocket centering, stale features, report)."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ACHE_PDB = ROOT / "examples" / "ache_demo" / "AChE_screening_v2" / "4EY7.pdb"


def _raw_e20_centroid_chain_a() -> np.ndarray:
    """Independent oracle: mean of heavy-atom coordinates of E20 on chain A, parsed from PDB columns."""
    coords = []
    for line in ACHE_PDB.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == "E20" and line[21] == "A":
            element = line[76:78].strip().upper()
            if element == "H":
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    assert coords, "demo PDB must contain E20 on chain A"
    return np.mean(np.array(coords), axis=0)


def _clean_copy(tmp_path: Path) -> Path:
    from prepare_protein import write_clean_protein_pdb

    clean = tmp_path / "receptor_clean.pdb"
    write_clean_protein_pdb(ACHE_PDB, clean)
    assert "E20" not in clean.read_text(encoding="utf-8", errors="replace")
    return clean


def test_reference_ligand_centers_on_e20_from_raw_pdb(tmp_path: Path) -> None:
    from docking_common import ca_centroid_chain, resolve_center

    clean = _clean_copy(tmp_path)
    cfg = {"protein": {"chain": "A", "pocket_center": "auto", "reference_ligand_resname": "E20"}}
    center = np.array(resolve_center(cfg, clean, raw_pdb=ACHE_PDB))
    expected = _raw_e20_centroid_chain_a()
    ca = ca_centroid_chain(clean, "A")
    assert np.allclose(center, expected, atol=1e-3)
    # The old silent fallback landed on the C-alpha centroid, far from the E20 active site.
    assert np.linalg.norm(center - ca) > 10.0


def test_unknown_reference_ligand_raises_instead_of_fallback(tmp_path: Path) -> None:
    from docking_common import resolve_center

    clean = _clean_copy(tmp_path)
    cfg = {"protein": {"chain": "A", "pocket_center": "auto", "reference_ligand_resname": "ZZZ"}}
    with pytest.raises(ValueError, match="ZZZ"):
        resolve_center(cfg, clean, raw_pdb=ACHE_PDB)


def test_missing_raw_pdb_with_reference_ligand_raises(tmp_path: Path) -> None:
    from docking_common import resolve_center

    clean = _clean_copy(tmp_path)
    cfg = {"protein": {"chain": "A", "pocket_center": "auto", "reference_ligand_resname": "E20"}}
    with pytest.raises(ValueError, match="E20"):
        resolve_center(cfg, clean, raw_pdb=tmp_path / "missing.pdb")


def test_auto_center_without_reference_ligand_still_uses_ca_centroid(tmp_path: Path) -> None:
    from docking_common import ca_centroid_chain, resolve_center

    clean = _clean_copy(tmp_path)
    cfg = {"protein": {"chain": "A", "pocket_center": "auto", "reference_ligand_resname": None}}
    assert np.allclose(resolve_center(cfg, clean), ca_centroid_chain(clean, "A"))


def _dock_project(tmp_project: Path, reference: str) -> Path:
    cfg = tmp_project / "config.yaml"
    cfg.write_text(
        f"""
protein:
  pdb_file: workspace/inputs/protein.pdb
  chain: "A"
  pocket_center: auto
  pocket_size: [20, 20, 20]
  reference_ligand_resname: {reference}
docking:
  exhaustiveness: 1
  num_modes: 1
  seed: 1
  cpu: 1
  gpu: false
paths:
  ligands: workspace/inputs/ligands.csv
  docking_results: workspace/outputs/docking_results.csv
  receptor_clean: workspace/outputs/receptor_clean.pdb
  receptor_pdbqt: workspace/outputs/receptor.pdbqt
  docked_dir: workspace/outputs/docked
  logs_dir: var/logs
""",
        encoding="utf-8",
    )
    shutil.copy(ACHE_PDB, tmp_project / "workspace" / "inputs" / "protein.pdb")
    from prepare_protein import write_clean_protein_pdb

    write_clean_protein_pdb(ACHE_PDB, tmp_project / "workspace" / "outputs" / "receptor_clean.pdb")
    (tmp_project / "workspace" / "outputs" / "receptor.pdbqt").write_text("ROOT\n", encoding="utf-8")
    pd.DataFrame([{"name": "Lig A", "smiles": "CC"}]).to_csv(
        tmp_project / "workspace" / "inputs" / "ligands.csv", index=False
    )
    return cfg


def _run_dock_ligands_mocked(cfg: Path, monkeypatch: pytest.MonkeyPatch, captured: dict) -> None:
    from unittest.mock import MagicMock, patch

    import dock_ligands

    def ctor(**kwargs):
        inst = MagicMock()
        inst.energies.return_value = [[[-7.0, 0, 0, 0, 0, 0]]]

        def maps(center, box_size):
            captured["center"] = tuple(center)

        inst.compute_vina_maps.side_effect = maps

        def write_pose(path, overwrite=True):
            Path(path).write_text("MODEL 1\nENDMDL\n", encoding="utf-8")

        inst.write_pose.side_effect = write_pose
        return inst

    def fake_smiles(_smi: str, out_pdbqt: Path) -> None:
        out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
        out_pdbqt.write_text("ROOT\nTORSDOF 0\n", encoding="utf-8")

    monkeypatch.setattr(dock_ligands, "smiles_to_pdbqt", fake_smiles)
    monkeypatch.setattr("shutil.which", lambda _: "/fake/obabel")
    monkeypatch.setattr("sys.argv", ["dock_ligands.py", "--config", str(cfg)])
    with patch.object(dock_ligands, "Vina", side_effect=ctor):
        dock_ligands.main()


def test_dock_ligands_cli_centers_box_on_e20(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    captured: dict = {}
    cfg = _dock_project(tmp_project, '"E20"')
    _run_dock_ligands_mocked(cfg, monkeypatch, captured)
    assert np.allclose(np.array(captured["center"]), _raw_e20_centroid_chain_a(), atol=1e-3)


def test_dock_ligands_cli_unknown_reference_ligand_fails(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _dock_project(tmp_project, '"ZZZ"')
    with pytest.raises(ValueError, match="ZZZ"):
        _run_dock_ligands_mocked(cfg, monkeypatch, {})


def test_dock_ligands_writes_relative_pose_paths(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _dock_project(tmp_project, "null")
    _run_dock_ligands_mocked(cfg, monkeypatch, {})
    ddf = pd.read_csv(tmp_project / "workspace" / "outputs" / "docking_results.csv")
    pose = str(ddf.loc[0, "pose_pdbqt"])
    assert not Path(pose).is_absolute()
    assert pose == "workspace/outputs/docked/Lig_A_best.pdbqt"
    assert (tmp_project / pose).is_file()


# ---------------------------------------------------------------- stale computed_features.csv


def _qsar_project(tmp_project: Path) -> dict:
    cfg = tmp_project / "config.yaml"
    cfg.write_text(
        """
qsar:
  fallback_to_ranking: true
  fallback_loo_r2_threshold: 10.0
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
    lig = tmp_project / "workspace" / "inputs" / "ligands.csv"
    dock = tmp_project / "workspace" / "outputs" / "docking_results.csv"
    pic = tmp_project / "workspace" / "inputs" / "curated_pIC50.csv"
    pd.DataFrame([{"name": n, "smiles": s} for n, s in (("A", "CC"), ("B", "CCC"), ("C", "CCCC"))]).to_csv(
        lig, index=False
    )
    pd.DataFrame(
        [
            {"name": "A", "affinity_kcal_mol": -7.0},
            {"name": "B", "affinity_kcal_mol": -6.0},
            {"name": "C", "affinity_kcal_mol": -5.0},
        ]
    ).to_csv(dock, index=False)
    pd.DataFrame(
        [
            {"name": "A", "pIC50": 5.0, "ic50_nM": 10000.0},
            {"name": "B", "pIC50": 6.0, "ic50_nM": 1000.0},
            {"name": "C", "pIC50": 7.0, "ic50_nM": 100.0},
        ]
    ).to_csv(pic, index=False)
    return {
        "cfg": cfg,
        "lig": lig,
        "dock": dock,
        "feat": tmp_project / "workspace" / "outputs" / "computed_features.csv",
    }


def _build(cfg: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    import build_qsar

    monkeypatch.setattr("sys.argv", ["build_qsar.py", "--config", str(cfg), *extra])
    build_qsar.main()


def _feature_be(feat: Path, name: str) -> float:
    df = pd.read_csv(feat)
    return float(df.loc[df["name"] == name, "binding_energy_kcal_mol"].iloc[0])


def test_updated_docking_results_rebuild_stale_features(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    p = _qsar_project(tmp_project)
    _build(p["cfg"], monkeypatch)
    assert _feature_be(p["feat"], "B") == pytest.approx(-6.0)

    d = pd.read_csv(p["dock"])
    d.loc[d["name"] == "B", "affinity_kcal_mol"] = -9.5
    d.to_csv(p["dock"], index=False)
    future = p["feat"].stat().st_mtime + 10
    os.utime(p["dock"], (future, future))

    capsys.readouterr()
    _build(p["cfg"], monkeypatch)
    err = capsys.readouterr().err
    assert _feature_be(p["feat"], "B") == pytest.approx(-9.5)
    assert "rebuilding stale" in err
    pred = pd.read_csv(tmp_project / "workspace" / "outputs" / "predictions.csv")
    assert float(pred.loc[pred["name"] == "B", "binding_energy_kcal_mol"].iloc[0]) == pytest.approx(-9.5)


def test_changed_binding_energies_rebuild_even_if_features_mtime_is_newer(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _qsar_project(tmp_project)
    _build(p["cfg"], monkeypatch)
    d = pd.read_csv(p["dock"])
    d.loc[d["name"] == "C", "affinity_kcal_mol"] = -8.25
    d.to_csv(p["dock"], index=False)
    past = p["feat"].stat().st_mtime - 100
    os.utime(p["dock"], (past, past))
    os.utime(p["lig"], (past, past))
    _build(p["cfg"], monkeypatch)
    assert _feature_be(p["feat"], "C") == pytest.approx(-8.25)


def test_changed_ligand_set_rebuilds_features(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _qsar_project(tmp_project)
    _build(p["cfg"], monkeypatch)
    lig = pd.read_csv(p["lig"])
    lig = pd.concat([lig, pd.DataFrame([{"name": "D", "smiles": "CCCCC"}])], ignore_index=True)
    lig.to_csv(p["lig"], index=False)
    past = p["feat"].stat().st_mtime - 100
    os.utime(p["lig"], (past, past))
    os.utime(p["dock"], (past, past))
    _build(p["cfg"], monkeypatch)
    assert "D" in set(pd.read_csv(p["feat"])["name"])


def test_rebuild_features_flag_forces_rebuild(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    p = _qsar_project(tmp_project)
    _build(p["cfg"], monkeypatch)
    # Simulate hand-edited features that still match inputs; force flag must rewrite them.
    f = pd.read_csv(p["feat"])
    f.loc[f["name"] == "A", "covalent_factor"] = 1
    f.to_csv(p["feat"], index=False)
    capsys.readouterr()
    _build(p["cfg"], monkeypatch, "--rebuild-features")
    err = capsys.readouterr().err
    assert "--rebuild-features requested" in err
    f2 = pd.read_csv(p["feat"])
    assert int(f2.loc[f2["name"] == "A", "covalent_factor"].iloc[0]) == 0


def test_current_features_are_reused(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    p = _qsar_project(tmp_project)
    _build(p["cfg"], monkeypatch)
    before = p["feat"].stat().st_mtime_ns
    capsys.readouterr()
    _build(p["cfg"], monkeypatch)
    err = capsys.readouterr().err
    assert "rebuilding stale" not in err
    assert p["feat"].stat().st_mtime_ns == before


# ---------------------------------------------------------------- HTML report


def _fallback_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "name": "Dichlorvos",
                "binding_energy_kcal_mol": -4.97,
                "pIC50_pred": np.nan,
                "prediction_source": "fallback_ranking",
            },
            {
                "name": "Chlorpyrifos",
                "binding_energy_kcal_mol": -6.62,
                "pIC50_pred": np.nan,
                "prediction_source": "fallback_ranking",
            },
            {
                "name": "DOPO-HCA",
                "binding_energy_kcal_mol": -10.60,
                "pIC50_pred": np.nan,
                "prediction_source": "fallback_ranking",
            },
        ]
    )


def test_fallback_caption_reports_top_binding_energy_ligand() -> None:
    from generate_report import viewer_caption

    cap = viewer_caption(_fallback_df(), {"fallback_ranking": True})
    assert "DOPO-HCA" in cap
    assert "binding energy" in cap
    assert "predicted pIC50" not in cap
    assert "Dichlorvos" not in cap


def test_fallback_caption_detected_from_prediction_source() -> None:
    from generate_report import viewer_caption

    cap = viewer_caption(_fallback_df(), {})
    assert "DOPO-HCA" in cap
    assert "predicted pIC50" not in cap


def test_ols_caption_reports_highest_predicted_pic50() -> None:
    from generate_report import viewer_caption

    df = _fallback_df()
    df["pIC50_pred"] = [7.9, 6.1, 5.0]
    df["prediction_source"] = "global_univariate"
    cap = viewer_caption(df, {"fallback_ranking": False})
    assert "Highest predicted pIC50 in table: <b>Dichlorvos</b>" in cap


def test_embed_3dmol_inlines_bundle_for_offline_viewing() -> None:
    from generate_report import VENDORED_3DMOL, embed_3dmol

    assert VENDORED_3DMOL.is_file()
    assert VENDORED_3DMOL.stat().st_size < 500_000
    markup = '<div id="v"></div><script>var x = $3Dmol;</script>'
    out = embed_3dmol(markup)
    assert '<script data-vendor="3Dmol.js">' in out
    assert "createViewer" in out
    assert out.index('<script data-vendor="3Dmol.js">') < out.index(markup)
    assert "</script" not in out[len('<script data-vendor="3Dmol.js">') : out.index("\n</script>\n<div")]


def _write_report_inputs(tmp_project: Path) -> Path:
    out = tmp_project / "workspace" / "outputs"
    docked = out / "docked"
    docked.mkdir(parents=True, exist_ok=True)
    (docked / "Dichlorvos_best.pdbqt").write_text(
        "MODEL 1\n" "HETATM    1  C   LIG     1       0.000   0.000   0.000  1.00  0.00     0.000 C \n" "ENDMDL\n",
        encoding="utf-8",
    )
    df = _fallback_df()
    df["pIC50_exp"] = [7.69, 7.96, np.nan]
    df.to_csv(out / "predictions.csv", index=False)
    (out / "metrics.json").write_text(
        json.dumps({"fallback_ranking": True, "selected_model": "none (ranking by binding_energy_kcal_mol)"}),
        encoding="utf-8",
    )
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
  pose_glob: workspace/outputs/docked/*_best.pdbqt
""",
        encoding="utf-8",
    )
    return cfg


def test_generated_report_fallback_caption_and_inline_3dmol(tmp_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("py3Dmol")
    if shutil.which("obabel") is None:
        pytest.skip("obabel not installed")
    import generate_report

    cfg = _write_report_inputs(tmp_project)
    monkeypatch.setattr("sys.argv", ["generate_report.py", "--config", str(cfg)])
    generate_report.main()
    page = (tmp_project / "workspace" / "outputs" / "qsar_report.html").read_text(encoding="utf-8")
    m = re.search(r"Example pose \(glob match\): [^<]*\. (.*?)</p>", page)
    assert m, "viewer caption missing"
    caption = m.group(1)
    assert "Top-ranked ligand by binding energy: <b>DOPO-HCA</b>" in caption
    assert "predicted pIC50" not in caption
    assert '<script data-vendor="3Dmol.js">' in page


def test_relative_to_base_helper(tmp_path: Path) -> None:
    from docking_common import relative_to_base

    target = tmp_path / "workspace" / "outputs" / "docked" / "x_best.pdbqt"
    assert relative_to_base(target, tmp_path) == "workspace/outputs/docked/x_best.pdbqt"
    assert relative_to_base(Path("workspace/outputs/docked/x_best.pdbqt"), tmp_path) == (
        "workspace/outputs/docked/x_best.pdbqt"
    )
