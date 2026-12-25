#!/usr/bin/env python3
"""
Co-crystallized ligand redocking RMSD verification utility (e.g., donepezil E20 in PDB 4EY7).

Uses deterministic seeded RDKit 3D ligand preparation + AutoDock Vina and computes
in-place, symmetry-aware heavy-atom RMSD (without superposition) against the crystal pose.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Sequence

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from docking_common import reference_ligand_centroid, smiles_to_pdbqt

DONEPEZIL_SMILES = "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"


def extract_residue_pdb_block(pdb_path: Path, chain_id: str, resname: str) -> str:
    """Extract ATOM/HETATM lines for a specific chain and residue name from a PDB file."""
    target_res = resname.strip().upper()
    target_chain = chain_id.strip()
    lines = []
    with open(pdb_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("HETATM", "ATOM")):
                rname = line[17:20].strip().upper()
                cid = line[21].strip() if len(line) > 21 else ""
                if rname == target_res and cid == target_chain:
                    lines.append(line)
    if not lines:
        raise ValueError(f"Residue {resname!r} on chain {chain_id!r} not found in {pdb_path}")
    return "".join(lines) + "END\n"


def pdbqt_to_pdb_block(pdbqt_text: str) -> str:
    """Convert a single-pose PDBQT string to a minimal PDB block (stripping AutoDock columns)."""
    lines = []
    for line in pdbqt_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            lines.append(line[:66].ljust(66))
    return "\n".join(lines) + "\nEND\n"


def compute_heavy_atom_rmsd(ref_pdb_block: str, docked_pdbqt_text: str, smiles: str) -> float:
    """
    Compute in-place, symmetry-aware heavy-atom RMSD (A) between crystal and docked poses.

    Does NOT superimpose the docked pose onto the reference pose (uses rdMolAlign.CalcRMS),
    so the returned RMSD directly reflects docking accuracy in the receptor coordinate frame.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None:
        raise ValueError(f"Invalid template SMILES: {smiles!r}")
    ref_mol = Chem.MolFromPDBBlock(ref_pdb_block, removeHs=True, sanitize=False)
    if ref_mol is None:
        raise ValueError("Failed to parse reference ligand PDB block")
    dock_pdb = pdbqt_to_pdb_block(docked_pdbqt_text)
    dock_mol = Chem.MolFromPDBBlock(dock_pdb, removeHs=True, sanitize=False)
    if dock_mol is None:
        raise ValueError("Failed to parse docked ligand PDBQT block")

    ref_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, ref_mol)
    dock_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, dock_mol)
    return float(rdMolAlign.CalcRMS(ref_bo, dock_bo))


def redock_reference_ligand(
    pdb_path: Path,
    receptor_pdbqt: Path,
    *,
    resname: str = "E20",
    chain_id: str = "A",
    smiles: str = DONEPEZIL_SMILES,
    seed: int = 42,
    exhaustiveness: int = 8,
    box_size: Sequence[float] = (20.0, 20.0, 20.0),
    cpu: int = 0,
    rmsd_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Redock a co-crystallized ligand into its receptor and return affinity + heavy-atom RMSD."""
    from vina import Vina

    center = reference_ligand_centroid(pdb_path, chain_id, resname)
    if center is None:
        raise ValueError(f"Reference ligand {resname!r} not found on chain {chain_id!r} in {pdb_path}")
    ref_pdb = extract_residue_pdb_block(pdb_path, chain_id, resname)

    with tempfile.TemporaryDirectory() as td:
        lig_pdbqt = Path(td) / f"{resname}_lig.pdbqt"
        smiles_to_pdbqt(smiles, lig_pdbqt, seed=seed)
        v = Vina(sf_name="vina", cpu=cpu, seed=seed)
        v.set_receptor(str(receptor_pdbqt))
        v.compute_vina_maps(center=[float(x) for x in center], box_size=[float(x) for x in box_size])
        v.set_ligand_from_file(str(lig_pdbqt))
        v.dock(exhaustiveness=exhaustiveness, n_poses=9)
        energies = v.energies(n_poses=9)
        affinity = float(energies[0][0])
        top_pose = v.poses(n_poses=1)

    rmsd = compute_heavy_atom_rmsd(ref_pdb, top_pose, smiles)
    return {
        "resname": resname,
        "chain": chain_id,
        "seed": seed,
        "exhaustiveness": exhaustiveness,
        "center": [round(float(x), 3) for x in center],
        "affinity_kcal_mol": round(affinity, 3),
        "rmsd_angstrom": round(rmsd, 3),
        "threshold_angstrom": rmsd_threshold,
        "passed": bool(rmsd < rmsd_threshold),
    }


def main() -> None:
    """CLI entry for co-crystallized ligand redocking verification."""
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Verify AutoDock Vina redocking RMSD against a crystal ligand.")
    ap.add_argument(
        "--pdb",
        type=Path,
        default=repo / "examples/ache_demo/AChE_screening_v2/4EY7.pdb",
    )
    ap.add_argument(
        "--receptor-pdbqt",
        type=Path,
        default=repo / "examples/ache_demo/AChE_screening_v2/receptor.pdbqt",
    )
    ap.add_argument("--resname", default="E20")
    ap.add_argument("--chain", default="A")
    ap.add_argument("--smiles", default=DONEPEZIL_SMILES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--cpu", type=int, default=0)
    ap.add_argument("--rmsd-threshold", type=float, default=2.0)
    args = ap.parse_args()

    res = redock_reference_ligand(
        args.pdb,
        args.receptor_pdbqt,
        resname=args.resname,
        chain_id=args.chain,
        smiles=args.smiles,
        seed=args.seed,
        exhaustiveness=args.exhaustiveness,
        cpu=args.cpu,
        rmsd_threshold=args.rmsd_threshold,
    )
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(
            f"Redocking RMSD {res['rmsd_angstrom']:.3f} A exceeded threshold {res['threshold_angstrom']:.2f} A"
        )


if __name__ == "__main__":
    main()
