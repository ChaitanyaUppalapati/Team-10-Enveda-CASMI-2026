"""Member 1's two MLP architectures. Owner: Member 1.

Both read a spectrum as a fixed-length vector built on the GPU from its peaks:

    fragment intensity   1-Da bins up to ``n_bins``            (where the peaks are)
    fragment mass defect intensity-weighted fractional mass    (what they are made of: H-rich vs O/N/S-rich)
    neutral-loss intensity  precursor - fragment, 1-Da bins    (what fell off)
    neutral-loss mass defect

The team's ResidualMLP (Member 3) sees only the first channel, so two fragments 0.03 Da apart, which usually differ
in elemental composition, look identical to it. The mass-defect channels keep exact-mass information without fine
bins, and the neutral-loss channels describe the molecule's substructures independently of the precursor mass.

Architecture 1, ``FingerprintMLP``: residual MLP from those features (+ precursor, adduct) to the 2,048-bit
Morgan fingerprint, trained with BCE per spectrum. A molecule's prediction is the mean of its spectra's
probabilities; candidates are scored by Bernoulli log-likelihood (which bits are confidently on/off matters, not
only the overlap that soft Tanimoto measures).

Architecture 2, ``ConditionedRetriever``: the same features through a residual MLP whose blocks are modulated
(FiLM) by the acquisition conditions: adduct, collision energy, instrument (timsTOF or not) and ion mode. Fragments
change with collision energy and adduct, so the encoder is told them instead of averaging over them. A molecule's
spectra are pooled by gated attention (mean at initialisation), and the model is trained contrastively (InfoNCE)
to pick the molecule's own structure over the batch and over same-mass hard negatives from its candidate window,
with a fingerprint head as an auxiliary loss. This is the objective Member 7 found decisive for the transformer,
applied to a conditioned MLP: it is cheaper and sees different evidence, so it adds diversity to the fusion.

No competition data or RDKit is needed here: everything works on padded peak arrays and packed fingerprints.
"""

from __future__ import annotations

import contextlib
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

FP_BITS = 2048
MAX_SET = 16


# ---------- features ----------


class SpectrumFeatures(nn.Module):
    """Padded peaks (B, P) -> (B, 2 * n_bins + 2 * nl_bins). Padding has intensity 0."""

    def __init__(self, n_bins: int = 1000, nl_bins: int = 500):
        super().__init__()
        self.n_bins, self.nl_bins = n_bins, nl_bins

    @property
    def dim(self) -> int:
        return 2 * self.n_bins + 2 * self.nl_bins

    def _channel(self, value, weight, valid, n):
        b = value.floor().long().clamp(0, n - 1)
        w = torch.where(valid, weight, torch.zeros_like(weight))
        inten = torch.zeros(value.size(0), n, device=value.device, dtype=weight.dtype)
        inten.scatter_add_(1, b, w)
        defect = torch.zeros_like(inten)
        defect.scatter_add_(1, b, w * (value - value.floor()))
        return inten, defect / inten.clamp(min=1e-6)

    def forward(self, mz, intensity, precursor):
        mz, intensity = mz.float(), intensity.float()
        valid = intensity > 0
        w = torch.sqrt(intensity / intensity.amax(1, keepdim=True).clamp(min=1e-6))
        frag, frag_d = self._channel(mz, w, valid & (mz < self.n_bins), self.n_bins)
        loss = precursor.float().unsqueeze(1) - mz
        nl_valid = valid & (loss > 0.5) & (loss < self.nl_bins)
        nl, nl_d = self._channel(loss.clamp(min=0), w, nl_valid, self.nl_bins)
        return torch.cat([frag, frag_d, nl, nl_d], dim=1)


class Block(nn.Module):
    """Pre-norm residual block, optionally FiLM-modulated after the norm."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x, film=None):
        h = self.norm(x)
        if film is not None:
            gamma, beta = film
            h = h * (1 + gamma) + beta
        return x + self.ff(h)


# ---------- Architecture 1: fingerprint MLP ----------


class FingerprintMLP(nn.Module):
    """Spectrum features + precursor + adduct -> Morgan fingerprint logits. Same call signature as the team's
    ResidualMLP, so ``casmi_pipeline.train_model`` and ``predict_probs`` train and run it unchanged."""

    def __init__(self, n_bins=1000, nl_bins=500, width=2048, depth=4, dropout=0.2, n_adducts=16, fp_bits=FP_BITS):
        super().__init__()
        self.features = SpectrumFeatures(n_bins, nl_bins)
        self.adduct = nn.Embedding(n_adducts, 32)
        self.stem = nn.Sequential(nn.Linear(self.features.dim + 33, width), nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([Block(width, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, fp_bits))

    def embed(self, mz, intensity, precursor, adduct):
        x = torch.cat([self.features(mz, intensity, precursor), (precursor.float() / 1000.0).unsqueeze(1),
                       self.adduct(adduct.clamp(0, self.adduct.num_embeddings - 1))], dim=1)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, mz, intensity, precursor, adduct):
        return self.head(self.embed(mz, intensity, precursor, adduct))


# ---------- Architecture 2: conditioned contrastive MLP ----------


class GatedPool(nn.Module):
    """Gated attention over a molecule's spectra (Ilse et al., 2018); exactly the mean at initialisation."""

    def __init__(self, d: int, att: int = 128):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(d, att), nn.Linear(d, att), nn.Linear(att, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)

    def forward(self, h, mask):
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).float()
        a = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=1)
        return (a.unsqueeze(-1).to(h.dtype) * h).sum(1)


class ConditionedRetriever(nn.Module):
    """FiLM-conditioned residual MLP spectrum encoder + gated pooling + molecule encoder (CLIP-style scores)."""

    N_COND = 4  # collision energy / 100, collision energy missing, timsTOF, positive mode

    def __init__(self, n_bins=1000, nl_bins=500, width=1536, depth=3, dropout=0.15, emb=256, n_adducts=16,
                 fp_bits=FP_BITS):
        super().__init__()
        self.features = SpectrumFeatures(n_bins, nl_bins)
        self.adduct = nn.Embedding(n_adducts, 32)
        self.stem = nn.Sequential(nn.Linear(self.features.dim + 1, width), nn.GELU(), nn.Dropout(dropout))
        self.cond = nn.Sequential(nn.Linear(32 + self.N_COND, 256), nn.GELU(), nn.Linear(256, depth * 2 * width))
        nn.init.zeros_(self.cond[-1].weight)  # FiLM starts as the identity
        nn.init.zeros_(self.cond[-1].bias)
        self.blocks = nn.ModuleList([Block(width, dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.pool = GatedPool(width)
        self.mol = nn.Sequential(nn.Linear(fp_bits, 1024), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(1024),
                                 nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, width))
        self.q_proj, self.m_proj = nn.Linear(width, emb), nn.Linear(width, emb)
        self.fp_head = nn.Linear(width, fp_bits)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.width, self.depth = width, depth

    def scale(self):
        return self.log_scale.clamp(max=math.log(100.0)).exp()

    def spectra(self, mz, intensity, precursor, adduct, cond):
        """One vector per spectrum. cond: (B, N_COND) float."""
        x = torch.cat([self.features(mz, intensity, precursor), (precursor.float() / 1000.0).unsqueeze(1)], dim=1)
        h = self.stem(x)
        c = torch.cat([self.adduct(adduct.clamp(0, self.adduct.num_embeddings - 1)), cond.float()], dim=1)
        film = self.cond(c).view(-1, self.depth, 2, self.width)
        for i, blk in enumerate(self.blocks):
            h = blk(h, (film[:, i, 0], film[:, i, 1]))
        return self.out_norm(h)

    def query(self, h, mask):
        pooled = self.pool(h, mask)
        return F.normalize(self.q_proj(pooled).float(), dim=-1), self.fp_head(pooled)

    def molecules(self, bits):
        return F.normalize(self.m_proj(self.mol(bits)).float(), dim=-1)


class _Dim:
    def __init__(self, out_features):
        self.out_features = out_features


class RetrieverEnsemble(nn.Module):
    """Several trained ConditionedRetrievers (e.g. seeds) behind the same interface.

    Spectrum vectors are concatenated; query and molecule vectors are the members' unit vectors concatenated and
    divided by sqrt(k), so a query . molecule dot product is the members' mean cosine.
    """

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.widths = [m.width for m in members]
        self.width = sum(self.widths)
        emb = sum(m.q_proj.out_features for m in members)
        self.q_proj = self.m_proj = _Dim(emb)
        self.norm = math.sqrt(len(members))

    def spectra(self, mz, intensity, precursor, adduct, cond):
        return torch.cat([m.spectra(mz, intensity, precursor, adduct, cond) for m in self.members], dim=-1)

    def query(self, h, mask):
        outs = [m.query(hi, mask) for m, hi in zip(self.members, torch.split(h, self.widths, dim=-1), strict=True)]
        return torch.cat([q for q, _ in outs], dim=-1) / self.norm, torch.stack([f for _, f in outs]).mean(0)

    def molecules(self, bits):
        return torch.cat([m.molecules(bits) for m in self.members], dim=-1) / self.norm


def condition_matrix(collision_energy, instrument, mode) -> np.ndarray:
    """(N, 4) float32 conditions from per-spectrum collision energy (eV, NaN = unknown), instrument and ion mode."""
    ce = np.asarray(collision_energy, dtype=np.float64)
    missing = ~np.isfinite(ce)
    out = np.zeros((len(ce), ConditionedRetriever.N_COND), dtype=np.float32)
    out[:, 0] = np.where(missing, 0.0, np.clip(ce, 0, 200) / 100.0)
    out[:, 1] = missing
    out[:, 2] = np.char.lower(np.asarray(instrument, dtype=str)) == "timstof"
    out[:, 3] = np.char.startswith(np.char.lower(np.asarray(mode, dtype=str)), "pos")
    return out


# ---------- contrastive training helpers ----------


def unpack(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2).float()


def window_bounds(pool_mass, masses, ppm):
    """[lo, hi) of each mass's +-ppm window in a mass-sorted pool (same rule as casmi_pipeline.window_indices)."""
    masses = np.asarray(masses, dtype=np.float64)
    tol = masses * ppm * 1e-6
    return np.searchsorted(pool_mass, masses - tol), np.searchsorted(pool_mass, masses + tol, side="right")


def sample_negatives(rng, pos, lo, hi, n_neg, n_pool):
    """(B, n_neg) pool indices from each positive's own window, never the positive; random if the window is empty."""
    pos, lo, hi = (np.asarray(a, dtype=np.int64) for a in (pos, lo, hi))
    others = np.maximum(hi - lo - 1, 0)
    r = lo[:, None] + np.floor(rng.random((len(pos), n_neg)) * np.maximum(others, 1)[:, None]).astype(np.int64)
    r = np.where(r >= pos[:, None], r + 1, r)
    rand = rng.integers(0, n_pool, size=r.shape)
    rand = np.where(rand == pos[:, None], (rand + 1) % n_pool, rand)
    return np.where((others > 0)[:, None], r, rand)


def info_nce(q, m_pos, m_neg, scale):
    """Each anchor picks its own structure over the batch's other positives and its own hard negatives."""
    logits = torch.cat([q @ m_pos.T, torch.einsum("be,bhe->bh", q, m_neg)], dim=1) * scale
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def sample_sets(groups, keys, rng, max_set=8):
    """Test-like subsets (geometric sizes, median 3) of each molecule's spectra."""
    sizes = np.minimum(rng.geometric(0.25, size=len(keys)), max_set)
    return [rng.choice(groups[k], size=min(int(s), len(groups[k])), replace=False) for k, s in zip(keys, sizes,
                                                                                                    strict=True)]


def pad(sets, h):
    """Gather per-spectrum rows of h into (B, N, D) plus a mask."""
    n_max = max(len(s) for s in sets)
    index = np.zeros((len(sets), n_max), dtype=np.int64)
    mask = np.zeros((len(sets), n_max), dtype=bool)
    for i, rows in enumerate(sets):
        index[i, :len(rows)] = rows
        mask[i, :len(rows)] = True
    idx, msk = torch.from_numpy(index).to(h.device), torch.from_numpy(mask).to(h.device)
    return h[idx] * msk.unsqueeze(-1).to(h.dtype), msk


def train_retriever(model, spec, groups, train_keys, key_index, pool_fp, pool_mass, device, *, epochs=12, batch=256,
                    n_neg=31, lr=5e-4, max_set=8, ppm=10.0, aux_weight=0.3, max_minutes=45.0, seed=0, keep_prob=None,
                    score_fn=None, log=print):
    """InfoNCE training with same-mass hard negatives; keeps the epoch with the best ``score_fn(model)``.

    spec: per-row training arrays mz, intensity (N, P), precursor (N,), adduct (N,), cond (N, 4).
    groups: {key: row indices into spec}. pool_mass must be sorted. keep_prob: per-key chance to take part in an
    epoch. The learning rate warms up for 5% and follows a cosine over max(steps, minutes) progress.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    fp_dev = torch.as_tensor(pool_fp, device=device)
    t = {k: torch.as_tensor(v) for k, v in spec.items()}
    keys = list(train_keys)
    pos_all = np.array([key_index[k] for k in keys], dtype=np.int64)
    lo_all, hi_all = window_bounds(pool_mass, pool_mass[pos_all], ppm)
    keep_prob = np.ones(len(keys)) if keep_prob is None else np.asarray(keep_prob, dtype=float)
    steps_total = max(int(epochs * keep_prob.sum() // batch), 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else contextlib.nullcontext
    start, step, best, best_state, hist = time.time(), 0, -math.inf, None, []

    def progress():
        return max(step / steps_total, (time.time() - start) / 60 / max_minutes)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(np.flatnonzero(rng.random(len(keys)) < keep_prob))
        tot = {"nce": 0.0, "bce": 0.0, "n": 0}
        for s in range(0, len(order) - batch + 1, batch):
            p = progress()
            f = p / 0.05 if p < 0.05 else 0.5 * (1 + math.cos(math.pi * min((p - 0.05) / 0.95, 1.0)))
            for g in opt.param_groups:
                g["lr"] = lr * max(f, 0.0)
            sel = order[s:s + batch]
            sets = sample_sets(groups, [keys[j] for j in sel], rng, max_set)
            rows = np.concatenate(sets)
            local = np.split(np.arange(len(rows)), np.cumsum([len(x) for x in sets])[:-1])
            neg = sample_negatives(rng, pos_all[sel], lo_all[sel], hi_all[sel], n_neg, len(pool_mass))
            r = torch.as_tensor(rows)
            with autocast():
                h = model.spectra(t["mz"][r].to(device), t["intensity"][r].to(device), t["precursor"][r].to(device),
                                  t["adduct"][r].to(device), t["cond"][r].to(device))
                hs, mask = pad(local, h)
                q, fp_logits = model.query(hs, mask)
                idx = torch.as_tensor(np.concatenate([pos_all[sel][:, None], neg], 1), device=device)
                bits = unpack(fp_dev[idx.flatten()])
                m = model.molecules(bits).view(len(sel), 1 + n_neg, -1)
                nce = info_nce(q, m[:, 0], m[:, 1:], model.scale())
                bce = F.binary_cross_entropy_with_logits(fp_logits.float(), bits.view(len(sel), 1 + n_neg, -1)[:, 0])
                loss = nce + aux_weight * bce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            tot["nce"] += float(nce.detach())
            tot["bce"] += float(bce.detach())
            tot["n"] += 1
            if progress() >= 1.0:
                break
        row = {"epoch": ep + 1, "minutes": round((time.time() - start) / 60, 2),
               "train_nce": tot["nce"] / max(tot["n"], 1), "train_bce": tot["bce"] / max(tot["n"], 1)}
        if score_fn is not None:
            model.eval()
            row["val_mrr"] = float(score_fn(model))
        hist.append(row)
        log(row)
        crit = row.get("val_mrr", -row["train_nce"])
        if crit > best or best_state is None:
            best, best_state = crit, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if progress() >= 1.0:
            break
    model.load_state_dict(best_state)
    return model.eval(), pd.DataFrame(hist)


# ---------- inference: per-molecule window scores ----------


@torch.no_grad()
def spectrum_vectors(model, mz, intensity, precursor, adduct, cond, device, batch=4096):
    out = []
    for i in range(0, len(mz), batch):
        sl = slice(i, i + batch)
        out.append(model.spectra(torch.as_tensor(mz[sl], device=device), torch.as_tensor(intensity[sl], device=device),
                                 torch.as_tensor(precursor[sl], dtype=torch.float32, device=device),
                                 torch.as_tensor(adduct[sl], device=device),
                                 torch.as_tensor(cond[sl], device=device)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, model.width)


@torch.no_grad()
def query_vectors(model, sets, H, device, chunk=1024):
    """(n_sets, emb) normalised query vector per molecule."""
    out = []
    for s in range(0, len(sets), chunk):
        h, mask = pad(sets[s:s + chunk], H)
        q, _ = model.query(h.to(device), mask.to(device))
        out.append(q.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.q_proj.out_features), np.float32)


@torch.no_grad()
def molecule_vectors(model, pool_fp, indices, device, chunk=8192):
    """(sorted unique pool indices, their vectors)."""
    uniq = np.unique(np.asarray(indices, dtype=np.int64))
    vecs = [model.molecules(unpack(torch.as_tensor(pool_fp[uniq[s:s + chunk]], device=device))).cpu().numpy()
            for s in range(0, len(uniq), chunk)]
    return uniq, (np.concatenate(vecs) if vecs else np.zeros((0, model.m_proj.out_features), np.float32))


def window_cosine(model, pool_fp, pool_mass, masses: pd.Series, q, device, ppm=10.0):
    """{molecule: (window indices, cosine)} for Architecture 2, in the form of full.window_similarity."""
    lo, hi = window_bounds(pool_mass, masses.to_numpy(), ppm)
    allidx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)] + [np.zeros(0, np.int64)])
    uniq, mat = molecule_vectors(model, pool_fp, allidx, device)
    out = {}
    for (mol, _), a, b, qi in zip(masses.items(), lo, hi, q, strict=True):
        idx = np.arange(a, b)
        out[mol] = (idx, (mat[np.searchsorted(uniq, idx)] @ qi).astype(np.float32) if len(idx)
                    else np.zeros(0, np.float32))
    return out


def mean_probs(probs, sets):
    """(n_sets, F) mean of per-spectrum probabilities for each molecule."""
    return np.stack([probs[np.asarray(s)].mean(0) for s in sets]) if sets else np.zeros((0, probs.shape[1]))


def bernoulli_loglik(p, bits):
    """Mean per-bit log-likelihood of candidate fingerprints (K, F) under predicted probabilities p (F,)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    b = np.asarray(bits, dtype=np.float64)
    return (b @ (np.log(p) - np.log1p(-p)) + np.log1p(-p).sum()) / len(p)


def window_loglik(pool_fp, pool_mass, masses: pd.Series, probs, ppm=10.0):
    """{molecule: (window indices, log-likelihood)} for Architecture 1."""
    lo, hi = window_bounds(pool_mass, masses.to_numpy(), ppm)
    out = {}
    for (mol, _), a, b, p in zip(masses.items(), lo, hi, probs, strict=True):
        idx = np.arange(a, b)
        out[mol] = (idx, bernoulli_loglik(p, np.unpackbits(pool_fp[idx], axis=1)).astype(np.float32) if len(idx)
                    else np.zeros(0, np.float32))
    return out


def lineup_features(prefix, score, formulas):
    """Candidate score absolute and relative to its line-up and to the best same-formula candidate."""
    s = np.asarray(score, dtype=float)
    rank = np.empty(len(s))
    rank[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
    iso = pd.Series(s).groupby(np.asarray(formulas, dtype=object)).transform("max").to_numpy() if len(s) else s
    return pd.DataFrame({f"{prefix}": s, f"{prefix}_rank": rank, f"{prefix}_gap": s - (s.max() if len(s) else 0.0),
                         f"{prefix}_iso_gap": s - iso,
                         f"{prefix}_z": (s - s.mean()) / (s.std() + 1e-6) if len(s) else s})


def feature_names(prefix):
    return [prefix, f"{prefix}_rank", f"{prefix}_gap", f"{prefix}_iso_gap", f"{prefix}_z"]


def zfuse(windows, weights):
    """Per-window sum of z-scored first-stage scores. windows: list of {mol: (idx, score)} over the same windows."""
    def z(x):
        return (x - x.mean()) / (x.std() + 1e-6) if len(x) else x

    first = windows[0]
    return {m: (first[m][0], sum(w * z(d[m][1]) for d, w in zip(windows, weights, strict=True) if w))
            for m in first}


# ---------- data helpers ----------


def read_row_columns(parquet_path, row_ids, columns):
    """Selected columns for selected rows of a parquet file, in the order of row_ids. List-valued cells are
    reduced to their mean; columns the file lacks come back as NaN."""
    import pyarrow.parquet as pq

    row_ids = np.asarray(row_ids, dtype=np.int64)
    file = pq.ParquetFile(parquet_path)
    present = [c for c in columns if c in file.schema_arrow.names]
    out = {c: np.full(len(row_ids), np.nan, dtype=object) for c in columns}
    order = np.argsort(row_ids, kind="stable")
    sorted_ids = row_ids[order]
    start = 0
    for g in range(file.metadata.num_row_groups):
        n = file.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(sorted_ids, [start, start + n])
        if hi > lo and present:
            table = file.read_row_group(g, columns=present)
            local = sorted_ids[lo:hi] - start
            for c in present:
                vals = table[c].take(local).to_pylist()
                for target, v in zip(order[lo:hi], vals, strict=True):
                    if isinstance(v, list | tuple | np.ndarray):
                        v = float(np.mean(v)) if len(v) else np.nan
                    out[c][target] = v
        start += n
    return out
