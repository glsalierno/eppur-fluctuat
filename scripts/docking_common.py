"""Shared helpers for Vina docking scripts (paths, SMILES→PDBQT, pocket center)."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import yaml

try:
    from Bio.PDB import PDBParser
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install biopython: pip install biopython") from exc


def load_config(cfg_path: Path) -> dict:
    """
    Load repository YAML configuration.

    Parameters
    ----------
    cfg_path : pathlib.Path
        Path to ``config.yaml``.

    Returns
    -------
    dict
        Parsed configuration tree.

    Raises
    ------
    FileNotFoundError
        If ``cfg_path`` is missing.
    yaml.YAMLError
        On invalid YAML.
    """
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root_from_config(cfg_path: Path) -> Path:
    """
    Directory containing ``config.yaml`` (project root).

    Parameters
    ----------
    cfg_path : pathlib.Path
        Path to the configuration file.

    Returns
    -------
    pathlib.Path
        Resolved parent directory of ``cfg_path``.
    """
    return cfg_path.resolve().parent


def safe_name(name: str) -> str:
    """
    Sanitize a ligand name for filesystem-safe stems.

    Parameters
    ----------
    name : str
        Arbitrary compound label.

    Returns
    -------
    str
        ASCII-safe string truncated to 80 characters.
    """
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_")[:80]


def has_ligand_pdbqt_backend() -> bool:
    """Return True if either Meeko or Open Babel is available for PDBQT writing."""
    return importlib.util.find_spec("meeko") is not None or shutil.which("obabel") is not None


def smiles_to_3d_mol(smiles: str, seed: int = 42) -> Any:
    """
    Build a deterministic 3D RDKit conformer from SMILES using seeded ETKDGv3 + minimization.

    Parameters
    ----------
    smiles : str
        Input SMILES string.
    seed : int, optional
        Fixed random seed for reproducible ETKDGv3 embedding (default: 42).

    Returns
    -------
    rdkit.Chem.Mol
        3D molecule with explicit hydrogens and minimized coordinates.

    Raises
    ------
    ValueError
        If the SMILES cannot be parsed or 3D embedding fails.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise ValueError(f"RDKit 3D embedding failed for SMILES: {smiles!r}")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    return mol


def smiles_to_pdbqt(smiles: str, out_pdbqt: Path, *, seed: int = 42) -> None:
    """
    Convert SMILES to a deterministic 3D PDBQT file using seeded RDKit embedding.

    Uses RDKit ETKDGv3 (with fixed ``seed``) + MMFF94/UFF minimization to avoid the
    non-deterministic coordinate generation of ``obabel --gen3d``. Writes PDBQT via
    Meeko when installed, falling back to ``obabel`` format conversion on the fixed 3D
    SDF coordinates (without ``--gen3d``).

    Parameters
    ----------
    smiles : str
        Input SMILES.
    out_pdbqt : pathlib.Path
        Output PDBQT path.
    seed : int, optional
        Fixed random seed for RDKit 3D embedding (default: 42).

    Raises
    ------
    ValueError
        If SMILES parsing, 3D embedding, or Meeko PDBQT preparation fails.
    RuntimeError
        If neither ``meeko`` nor ``obabel`` is available.
    subprocess.CalledProcessError
        If fallback ``obabel`` conversion fails.
    """
    mol = smiles_to_3d_mol(smiles, seed=seed)
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)

    if importlib.util.find_spec("meeko") is not None:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prep = MoleculePreparation()
        setups = prep.prepare(mol)
        if not setups:
            raise ValueError(f"Meeko produced no setup for SMILES: {smiles!r}")
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok:
            raise ValueError(f"Meeko PDBQT write failed for {smiles!r}: {err}")
        out_pdbqt.write_text(pdbqt_str, encoding="utf-8")
        return

    if shutil.which("obabel") is None:
        raise RuntimeError("Install meeko (pip install meeko gemmi) or Open Babel (obabel) to write PDBQT files.")

    from rdkit import Chem

    with tempfile.NamedTemporaryFile(suffix=".sdf", delete=False) as tmp:
        sdf_path = Path(tmp.name)
    try:
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(mol)
        writer.close()
        subprocess.run(
            ["obabel", str(sdf_path), "-O", str(out_pdbqt)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        sdf_path.unlink(missing_ok=True)


def ca_centroid_chain(pdb_path: Path, chain_id: str) -> Optional[np.ndarray]:
    """
    Centroid of Cα heavy atoms for standard amino-acid residues on a chain.

    Parameters
    ----------
    pdb_path : pathlib.Path
        PDB structure file.
    chain_id : str
        Chain identifier (e.g. ``A``).

    Returns
    -------
    numpy.ndarray or None
        Shape (3,) centroid in Å, or None if no Cα atoms found.
    """
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("p", pdb_path)
    coords: List[np.ndarray] = []
    for model in s:
        for chain in model:
            if chain.id != chain_id:
                continue
            for res in chain:
                if res.id[0] != " ":
                    continue
                if res.get_resname() in ("HOH", "WAT"):
                    continue
                if "CA" not in res:
                    continue
                a = res["CA"]
                if a.element and str(a.element).upper() != "H":
                    coords.append(a.coord)
    if not coords:
        return None
    return np.mean(np.array(coords), axis=0)


def reference_ligand_centroid(pdb_path: Path, chain_id: str, resname: str) -> Optional[np.ndarray]:
    """
    Centroid of heavy atoms for a hetero residue name (co-crystallized ligand).

    Parameters
    ----------
    pdb_path : pathlib.Path
        PDB structure file.
    chain_id : str
        Chain identifier.
    resname : str
        Residue name to match (hetero ligand).

    Returns
    -------
    numpy.ndarray or None
        Shape (3,) centroid in Å, or None if residue not found.
    """
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("p", pdb_path)
    coords: List[np.ndarray] = []
    for model in s:
        for chain in model:
            if chain.id != chain_id:
                continue
            for res in chain:
                if res.get_resname().strip().upper() != resname.strip().upper():
                    continue
                for atom in res:
                    if atom.element and str(atom.element).upper() != "H":
                        coords.append(atom.coord)
    if not coords:
        return None
    return np.mean(np.array(coords), axis=0)


def reference_ligand_centroid_any_chain(pdb_path: Path, resname: str) -> Optional[np.ndarray]:
    """
    Centroid of heavy atoms for ``resname`` on any chain (used when the configured chain has no copy).
    """
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("p", pdb_path)
    coords: List[np.ndarray] = []
    target = resname.strip().upper()
    for model in s:
        for chain in model:
            for res in chain:
                if res.get_resname().strip().upper() != target:
                    continue
                for atom in res:
                    if atom.element and str(atom.element).upper() != "H":
                        coords.append(atom.coord)
        break  # first model only
    if not coords:
        return None
    return np.mean(np.array(coords), axis=0)


def resolve_center(
    cfg: dict,
    clean_pdb: Path,
    raw_pdb: Optional[Path] = None,
) -> Tuple[float, float, float]:
    """
    Resolve docking box centre from ``protein`` configuration.

    When ``protein.reference_ligand_resname`` is set, the co-crystallized ligand is read
    from the raw input PDB (``raw_pdb``), because ``prepare_protein.py`` strips HETATM
    residues from ``receptor_clean.pdb``. If the reference ligand cannot be found, a
    ``ValueError`` is raised instead of silently falling back to the Cα centroid.

    Parameters
    ----------
    cfg : dict
        Full config (uses ``protein`` section).
    clean_pdb : pathlib.Path
        Clean receptor PDB used for Cα centroid coordinates.
    raw_pdb : pathlib.Path, optional
        Raw input receptor PDB (with HETATM ligands). Falls back to ``clean_pdb`` only
        when not given.

    Returns
    -------
    tuple of float
        ``(cx, cy, cz)`` in Å.

    Raises
    ------
    RuntimeError
        If ``pocket_center`` is ``auto`` but no Cα atoms are available.
    ValueError
        If ``pocket_center`` is misconfigured, or ``reference_ligand_resname`` is set
        but not found in the structure used for pocket centering.
    """
    prot = cfg.get("protein", {})
    pc = prot.get("pocket_center", "auto")
    chain = str(prot.get("chain", "A"))
    ref = prot.get("reference_ligand_resname")
    if isinstance(ref, str) and ref.strip():
        source = Path(raw_pdb) if raw_pdb is not None else Path(clean_pdb)
        if not source.is_file():
            raise ValueError(
                f"protein.reference_ligand_resname is '{ref.strip()}', but the receptor PDB "
                f"'{source.name}' was not found. Check protein.pdb_file in config.yaml."
            )
        cen = reference_ligand_centroid(source, chain, ref)
        if cen is None:
            cen = reference_ligand_centroid_any_chain(source, ref)
        if cen is None:
            raise ValueError(
                f"protein.reference_ligand_resname '{ref.strip()}' was not found in '{source.name}'. "
                "Pocket centering needs the raw input PDB that still contains the co-crystallized "
                "ligand (HETATM records); fix the residue name or set protein.pocket_center explicitly."
            )
        return float(cen[0]), float(cen[1]), float(cen[2])
    if isinstance(pc, (list, tuple)) and len(pc) == 3:
        return float(pc[0]), float(pc[1]), float(pc[2])
    if pc == "auto" or pc is None:
        cen = ca_centroid_chain(clean_pdb, chain)
        if cen is None:
            raise RuntimeError(f"Could not compute automatic pocket center for chain {chain}.")
        return float(cen[0]), float(cen[1]), float(cen[2])
    raise ValueError("protein.pocket_center must be 'auto', [x,y,z], or set reference_ligand_resname")


def relative_to_base(path: Path, base: Path) -> str:
    """
    Return ``path`` relative to the project root ``base`` with POSIX separators.

    Keeps generated CSV files portable and free of machine-specific absolute paths.
    Falls back to the absolute path only when ``path`` is on a different drive (Windows).
    """
    p = Path(path)
    if not p.is_absolute():
        p = Path(base) / p
    try:
        return Path(os.path.relpath(p.resolve(), Path(base).resolve())).as_posix()
    except ValueError:  # pragma: no cover - different drives on Windows
        return p.as_posix()


def vina_cpu_count(cfg: dict) -> int:
    """
    Effective CPU thread count for Vina from ``docking.cpu`` (0 = auto).

    Parameters
    ----------
    cfg : dict
        Configuration containing ``docking.cpu``.

    Returns
    -------
    int
        At least 1 worker thread.
    """
    dock = cfg.get("docking", {})
    cpu = int(dock.get("cpu", 0) or 0)
    return max(1, (os.cpu_count() or 4) if cpu <= 0 else cpu)


def log_path(cfg: dict, base: Path, stem: str) -> Path:
    """
    Path to a log file under configured ``paths.logs_dir``.

    Parameters
    ----------
    cfg : dict
        Full configuration.
    base : pathlib.Path
        Project root directory.
    stem : str
        Filename stem without extension.

    Returns
    -------
    pathlib.Path
        ``{logs_dir}/{stem}.log`` (directories created as needed).
    """
    paths = cfg.get("paths", {})
    log_dir = base / paths.get("logs_dir", "var/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{stem}.log"
