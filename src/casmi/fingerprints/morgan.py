"""Morgan fingerprints for all training structures (shared targets for every model).

Owner: Member 1 (support: Member 4). Schedule task: "Morgan fingerprints for all training
structures". Output: ``processed_dir/fingerprints/morgan_r{radius}_{n_bits}.npy`` with a
row-aligned ``morgan_r{radius}_{n_bits}_index.parquet`` (inchikey14). Each configuration has its
own index, so builds of different sizes, or from different data, in one directory never mix.
Requires ``pip install -e .[chem]``.

Build the shared files once::

    python -m casmi.fingerprints.morgan            # radius 2, 2048 bits

then load them anywhere with :func:`load_targets`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.interfaces import INCHIKEY14

DEFAULT_RADIUS = 2
DEFAULT_N_BITS = 2048


def _generator(radius: int, n_bits: int):
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def morgan_fingerprint(
    smiles: str, radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS, generator=None
) -> np.ndarray:
    """Return a uint8 bit vector for one SMILES string (all zeros if RDKit cannot parse it)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return np.zeros(n_bits, dtype=np.uint8)
    gen = generator or _generator(radius, n_bits)
    return gen.GetFingerprintAsNumPy(mol).astype(np.uint8)


def compute_targets(
    structures: pd.DataFrame, radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS
) -> tuple[np.ndarray, pd.DataFrame]:
    """Fingerprint every unique structure; return (matrix, index frame of inchikey14).

    ``structures`` needs ``inchikey14`` and ``smiles`` columns. One row per inchikey14 (the
    first SMILES seen), sorted by inchikey14. The index frame also has ``smiles`` and
    ``parsed`` (False where RDKit failed and the row is all zeros).
    """
    missing = {INCHIKEY14, "smiles"} - set(structures.columns)
    if missing:
        raise ValueError(f"structures is missing columns {sorted(missing)}")
    uniq = (structures.dropna(subset=[INCHIKEY14, "smiles"]).drop_duplicates(INCHIKEY14)
            .sort_values(INCHIKEY14).reset_index(drop=True)[[INCHIKEY14, "smiles"]])
    gen = _generator(radius, n_bits)
    matrix = np.zeros((len(uniq), n_bits), dtype=np.uint8)
    parsed = np.zeros(len(uniq), dtype=bool)
    for i, smi in enumerate(uniq.smiles):
        fp = morgan_fingerprint(smi, radius, n_bits, gen)
        matrix[i], parsed[i] = fp, fp.any()
    return matrix, uniq.assign(parsed=parsed)


def target_paths(processed_dir: str | Path, radius: int = DEFAULT_RADIUS,
                 n_bits: int = DEFAULT_N_BITS) -> tuple[Path, Path]:
    """(matrix path, index path) of one configuration; each configuration has its own index."""
    stem = Path(processed_dir) / "fingerprints" / f"morgan_r{radius}_{n_bits}"
    return stem.with_name(f"{stem.name}.npy"), stem.with_name(f"{stem.name}_index.parquet")


def save_targets(matrix: np.ndarray, index: pd.DataFrame, processed_dir: str | Path,
                 radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS) -> tuple[Path, Path]:
    """Write the matrix (bit-packed rows would break the shared format: kept as uint8 0/1)."""
    npy, idx = target_paths(processed_dir, radius, n_bits)
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, matrix)
    index.to_parquet(idx, index=False)
    return npy, idx


def load_targets(processed_dir: str | Path, radius: int = DEFAULT_RADIUS,
                 n_bits: int = DEFAULT_N_BITS) -> tuple[np.ndarray, pd.DataFrame]:
    """(matrix, index frame) written by :func:`save_targets`; row i of the matrix is index row i."""
    npy, idx = target_paths(processed_dir, radius, n_bits)
    matrix, index = np.load(npy), pd.read_parquet(idx)
    if len(matrix) != len(index):
        raise ValueError(f"{npy} has {len(matrix)} rows but {idx} has {len(index)}")
    return matrix, index


def main(argv: list[str] | None = None) -> None:
    from casmi.data.load import load_train
    from casmi.utils.config import load_paths

    ap = argparse.ArgumentParser(description="Morgan fingerprints for every training structure.")
    ap.add_argument("--radius", type=int, default=DEFAULT_RADIUS)
    ap.add_argument("--bits", type=int, default=DEFAULT_N_BITS)
    ap.add_argument("--processed-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.processed_dir or load_paths()["processed_dir"]
    matrix, index = compute_targets(load_train(columns=[INCHIKEY14, "smiles"]), a.radius, a.bits)
    npy, idx = save_targets(matrix, index, out, a.radius, a.bits)
    print(f"{len(index):,} structures ({(~index.parsed).sum():,} unparsed) -> {npy}, {idx}")


if __name__ == "__main__":
    main()
