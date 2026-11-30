"""PubChem funnel helpers: mass-window fetch, key + fingerprint, ensemble scoring, merge. Owner: Member 4.

Pipeline for one molecule: mass window from the PubChem index -> InChIKey14 + Morgan bits per candidate (RDKit) ->
ensemble logit ``mean_i(scale_i * cos(spectrum_emb_i, molecule_emb_i))`` -> merge with the main pool by key and re-rank
with a documentation prior. The funnel idea (mass window, fingerprint shortlist, documentation prior) follows the public
Kaggle write-ups for this competition; this is an independent implementation on our own models.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from casmi.candidates.pubchem_index import MassIndex


def fetch_windows(index: MassIndex, masses: dict, ppm: float = 10.0) -> pd.DataFrame:
    """Candidates for every molecule: ``mol, cid, mass, formula, pubmed, smiles`` (one row per candidate)."""
    parts = []
    for mol, mass in masses.items():
        w = index.window(float(mass), ppm)
        if len(w):
            w.insert(0, "mol", mol)
            parts.append(w)
    cols = ["mol", "cid", "mass", "formula", "pubmed", "smiles"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def _key_fp_chunk(args) -> tuple[list[str], list[np.ndarray]]:
    smiles, radius, sizes = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    gens = [rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n) for n in sizes]
    chooser = rdMolStandardize.LargestFragmentChooser()
    keys: list[str] = []
    bits = [np.zeros((len(smiles), n // 8), dtype=np.uint8) for n in sizes]
    for i, s in enumerate(smiles):
        key = ""
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                if len(Chem.GetMolFrags(mol)) > 1:
                    mol = chooser.choose(mol)
                key = Chem.MolToInchiKey(mol)[:14]
                for out, gen in zip(bits, gens, strict=True):
                    out[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(bool))
        except Exception:  # noqa: BLE001 - one bad record must not stop a multi-million row run
            key = ""
        keys.append(key if len(key) == 14 else "")
    return keys, bits


def key_and_fingerprints(smiles, sizes=(2048,), radius: int = 2, workers: int = 0, chunk: int = 20_000):
    """``(keys, {n_bits: packed_bits})``: InChIKey14 (largest fragment, ``''`` if unusable) and Morgan bits per size."""
    smiles, sizes = list(smiles), tuple(sizes)
    jobs = [(smiles[i : i + chunk], radius, sizes) for i in range(0, len(smiles), chunk)]
    if not jobs:
        return np.array([], dtype="U14"), {n: np.zeros((0, n // 8), dtype=np.uint8) for n in sizes}
    if len(jobs) > 1 and workers != 1:
        with ProcessPoolExecutor(max_workers=workers or None) as ex:
            parts = list(ex.map(_key_fp_chunk, jobs))
    else:
        parts = [_key_fp_chunk(j) for j in jobs]
    keys = np.array([k for p in parts for k in p[0]], dtype="U14")
    return keys, {n: np.concatenate([p[1][j] for p in parts]) for j, n in enumerate(sizes)}


def key_and_fingerprint(smiles, radius: int = 2, n_bits: int = 2048, workers: int = 0, chunk: int = 20_000):
    """``(keys, packed_bits)`` for one fingerprint size; see :func:`key_and_fingerprints`."""
    keys, bits = key_and_fingerprints(smiles, (n_bits,), radius, workers, chunk)
    return keys, bits[n_bits]


def model_logits(models, mol_embs, scales, packed_bits, device, batch: int = 8192) -> np.ndarray:
    """``scale_i * cosine_i`` of every candidate under each model: array ``(n_models, n_candidates)``.

    ``mol_embs[i]`` is the molecule's unit spectrum embedding under ``models[i]``. ``packed_bits`` holds the candidates'
    packed Morgan bits: one array when all models share a fingerprint size, or ``{n_bits: array}`` for mixed sizes
    (each model reads the array matching its ``n_bits``).
    """
    import torch

    sized = packed_bits if isinstance(packed_bits, dict) else {m.n_bits: packed_bits for m in models}
    n = len(next(iter(sized.values())))
    out = np.zeros((len(models), n), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch):
            bits = {k: torch.from_numpy(np.unpackbits(v[start : start + batch], axis=1).astype(np.float32)).to(device)
                    for k, v in sized.items()}  # fmt: skip
            for k, (model, emb, scale) in enumerate(zip(models, mol_embs, scales, strict=True)):
                vec = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(device)
                emb = model.encode_molecule(bits[model.n_bits])
                out[k, start : start + batch] = (scale * (emb @ vec)).cpu().numpy()
    return out


def ensemble_logits(models, mol_embs, scales, packed_bits, device, batch: int = 8192) -> np.ndarray:
    """Average of ``scale_i * cosine_i`` between each candidate and one molecule's embedding under each model."""
    return model_logits(models, mol_embs, scales, packed_bits, device, batch).mean(axis=0)


def merge_by_key(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge one molecule's candidate tables by ``key``: max logit, any flag, ``pubmed`` summed.

    Each frame needs ``key``; optional columns: ``logit``, ``pubmed`` (default 0), flags ``coconut`` / ``library``.
    Stereoisomers share an InChIKey14, so their PubMed counts add up (a documented skeleton).
    """
    allc = pd.concat(frames, ignore_index=True)
    for col, default in (("pubmed", 0), ("coconut", False), ("library", False)):
        allc[col] = allc[col].fillna(default) if col in allc else default
        allc[col] = allc[col].astype(type(default))
    grouped = allc.groupby("key", sort=False).agg(
        logit=("logit", "max"), pubmed=("pubmed", "sum"), coconut=("coconut", "max"), library=("library", "max")
    )
    return grouped.reset_index()


def union_shortlists(
    proto, queries, arrays, models, device, index: MassIndex, coconut_keys, ppm: float = 10.0,
    weight: float = 1.0, coconut_bonus: float = 4.0, library_bonus: float = 0.0, keep: int = 300, exclude_keys=(),
    chunk: int = 100, workers: int = 0, log=print,
):  # fmt: skip
    """Candidate tables per molecule: the team pool plus PubChem's mass window, best ``keep`` by the flat prior.

    Returns ``{molecule_id: DataFrame}`` sorted by ``base = logit + weight * ln(1 + PubMed) + coconut_bonus * coconut
    + library_bonus * library`` with columns key, smiles, formula, mass, logit (ensemble), pubmed, coconut, library,
    n_ref, ppm (error of the candidate's mass against the molecule's consensus mass), base. ``exclude_keys`` are pool
    structures to treat as unknown (pool-removal tests).
    """
    from . import contrastive as C

    cp, pool = proto.cp, proto.pool
    pkeys, pmass = pool.key.to_numpy(), pool.mass.to_numpy()
    psmiles, pform, pref = pool.smiles.to_numpy(), pool.formula.astype(str).to_numpy(), pool.n_ref.to_numpy()
    in_coco = np.array([k in coconut_keys for k in pkeys])
    skip = np.isin(pkeys, list(exclude_keys)) if len(exclude_keys) else np.zeros(len(pkeys), bool)
    specs = [C.embed_spectra(m, *arrays, device) for m in models]
    agg = [C.aggregate_embeddings(queries.molecule_id, s) for s in specs]
    mol_ids, mol_embs = agg[0][0], [a[1] for a in agg]
    pool_embs = [C.embed_pool(m, C.pool_fp_for(proto, m.n_bits), device) for m in models]
    sizes = sorted({m.n_bits for m in models})
    scales = [float(m.scale.item()) for m in models]
    masses = cp.consensus_masses(queries)
    out: dict = {}
    for c0 in range(0, len(mol_ids), chunk):
        ids = mol_ids[c0 : c0 + chunk]
        win = fetch_windows(index, {m: masses[m] for m in ids}, ppm)
        keys, bits = key_and_fingerprints(win.smiles, sizes, chunk=5000, workers=workers)
        ok = keys != ""
        win = win[ok].reset_index(drop=True)
        win["key"], bits = keys[ok], {n: b[ok] for n, b in bits.items()}
        groups = win.groupby("mol", sort=False).indices
        for j, mol in enumerate(ids, start=c0):
            mass = float(masses[mol])
            vecs = [e[j] for e in mol_embs]
            idx = cp.window_indices(pmass, mass, ppm)
            idx = idx[~skip[idx]]
            pl = sum(s * (e[idx].astype(np.float32) @ v) for e, s, v in zip(pool_embs, scales, vecs, strict=True))
            parts = [pd.DataFrame({"key": pkeys[idx], "smiles": psmiles[idx], "formula": pform[idx], "mass": pmass[idx],
                                   "logit": pl / len(models), "pubmed": 0.0, "coconut": in_coco[idx],
                                   "library": pref[idx] > 0, "n_ref": pref[idx]})]  # fmt: skip
            if mol in groups:
                g = win.iloc[groups[mol]]
                pm = g.groupby("key", sort=False).pubmed.sum()
                first = g.drop_duplicates("key")
                first_bits = {n: b[first.index.to_numpy()] for n, b in bits.items()}
                lg = ensemble_logits(models, vecs, scales, first_bits, device)
                parts.append(pd.DataFrame({"key": first.key.to_numpy(), "smiles": first.smiles.to_numpy(),
                                           "formula": first.formula.astype(str).to_numpy(),
                                           "mass": first.mass.to_numpy(),
                                           "logit": lg, "pubmed": pm.loc[first.key].to_numpy().astype(float),
                                           "coconut": False, "library": False, "n_ref": 0}))  # fmt: skip
            how = {"smiles": "first", "formula": "first", "mass": "first", "logit": "max", "pubmed": "sum",
                   "coconut": "max", "library": "max", "n_ref": "max"}  # fmt: skip
            m = pd.concat(parts, ignore_index=True).groupby("key", sort=False).agg(how).reset_index()
            m["coconut"], m["library"] = m.coconut.astype(bool), m.library.astype(bool)
            m["base"] = (m.logit + weight * np.log1p(m.pubmed) + coconut_bonus * m.coconut.astype(float)
                         + library_bonus * m.library.astype(float))  # fmt: skip
            top = m.sort_values("base", ascending=False, kind="stable").head(keep).reset_index(drop=True)
            top["ppm"] = (top.mass - mass) / mass * 1e6
            out[mol] = top
        log(f"union shortlists {min(c0 + chunk, len(mol_ids))}/{len(mol_ids)} molecules")
    return out


def rankings_from_tables(proto, ordered: dict, top: int = 25):
    """``(rankings, extended_pool)`` from per-molecule tables ordered best first (needs key, smiles, mass columns).

    Rankings hold indices into ``extended_pool``: the team pool followed by the PubChem structures that were chosen.
    Short lists are padded with the nearest-mass pool structures like the team's ranking does.

    Each call builds its OWN ``extended_pool``: always write a ranking with the pool returned by the same call. Mixing
    a ranking with another call's pool maps PubChem-only structures to the wrong SMILES (this corrupted a Kaggle
    submission once; see tests/spectrum_formula/test_funnel_tables.py).
    """
    cp, pool = proto.cp, proto.pool
    n_pool, pmass = len(pool), pool.mass.to_numpy()
    key_index = proto.key_index
    new_rows: dict[str, tuple] = {}
    for table in ordered.values():
        for k, smi, ms in zip(
            table.key.to_numpy()[:top], table.smiles.to_numpy()[:top], table.mass.to_numpy()[:top], strict=True
        ):
            if k not in key_index.index and k not in new_rows:
                new_rows[k] = (smi, float(ms))
    new_keys = list(new_rows)
    new_index = {k: n_pool + i for i, k in enumerate(new_keys)}
    extended = pd.concat([
        pool,
        pd.DataFrame({"key": new_keys, "smiles": [new_rows[k][0] for k in new_keys], "formula": "",
                      "mass": [new_rows[k][1] for k in new_keys], "n_ref": 0}),
    ], ignore_index=True)  # fmt: skip
    rankings = {}
    for mol, table in ordered.items():
        out = [int(key_index[k]) if k in key_index.index else new_index[k] for k in table.key.to_numpy()[:top]]
        if len(out) < top:
            known = set(out)
            mass = float(table.mass.iloc[0]) if len(table) else 0.0
            padded = cp.fill_to_k(np.array([i for i in out if i < n_pool], dtype=int), pmass, mass)
            out += [int(i) for i in padded if int(i) not in known][: top - len(out)]
        rankings[mol] = out
    return rankings, extended


def union_rankings(proto, queries, arrays, models, device, index: MassIndex, coconut_keys, **kw):
    """Flat-prior ranking of pool + PubChem per molecule: ``(rankings, extended_pool)``; see ``union_shortlists``."""
    shortlists = union_shortlists(proto, queries, arrays, models, device, index, coconut_keys, **kw)
    return rankings_from_tables(proto, shortlists)
