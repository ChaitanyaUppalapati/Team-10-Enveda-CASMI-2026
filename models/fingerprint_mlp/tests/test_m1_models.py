"""Member 1 checks for common/m1_models.py on synthetic data (no competition data, no RDKit).

Run with: pytest models/fingerprint_mlp/tests -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("member1_m1_models", HERE.parent / "common" / "m1_models.py")
m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m1)


def _spectra(n=6, p=10, seed=0):
    rng = np.random.default_rng(seed)
    mz = np.sort(rng.uniform(50, 400, size=(n, p)), axis=1).astype(np.float32)
    inten = rng.uniform(0.01, 1, size=(n, p)).astype(np.float32)
    inten[:, -3:] = 0  # padding
    mz[:, -3:] = 0
    prec = (mz.max(1) + 30).astype(np.float32)
    return mz, inten, prec


def test_features_channels():
    feats = m1.SpectrumFeatures(n_bins=500, nl_bins=200)
    mz = torch.tensor([[100.25, 150.75, 0.0]])
    inten = torch.tensor([[1.0, 0.25, 0.0]])
    x = feats(mz, inten, torch.tensor([200.0]))
    assert x.shape == (1, 2 * 500 + 2 * 200)
    frag, frag_d = x[0, :500], x[0, 500:1000]
    assert frag[100] == pytest.approx(1.0) and frag[150] == pytest.approx(0.5)  # sqrt-scaled
    assert frag_d[100] == pytest.approx(0.25, abs=1e-5) and frag_d[150] == pytest.approx(0.75, abs=1e-5)
    nl, nl_d = x[0, 1000:1200], x[0, 1200:]
    assert nl[99] == pytest.approx(1.0) and nl_d[99] == pytest.approx(0.75, abs=1e-4)  # 200 - 100.25 = 99.75
    assert frag.sum() == pytest.approx(1.5)  # the padding peak contributes nothing


def test_fingerprint_mlp_matches_team_signature():
    mz, inten, prec = _spectra()
    model = m1.FingerprintMLP(n_bins=500, nl_bins=200, width=64, depth=2)
    out = model(torch.as_tensor(mz), torch.as_tensor(inten), torch.as_tensor(prec),
                torch.zeros(len(mz), dtype=torch.long))
    assert out.shape == (len(mz), m1.FP_BITS)
    assert torch.isfinite(out).all()


def test_condition_matrix():
    c = m1.condition_matrix([20.0, np.nan], ["timsTOF", "Orbitrap"], ["positive", "negative"])
    assert np.allclose(c, [[0.2, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])


def test_film_is_identity_at_init_and_pool_is_mean():
    mz, inten, prec = _spectra()
    model = m1.ConditionedRetriever(n_bins=500, nl_bins=200, width=32, depth=2, emb=16).eval()
    args = (torch.as_tensor(mz), torch.as_tensor(inten), torch.as_tensor(prec), torch.zeros(len(mz), dtype=torch.long))
    a = model.spectra(*args, torch.zeros(len(mz), 4))
    b = model.spectra(*args, torch.ones(len(mz), 4))
    assert torch.allclose(a, b)  # zero-initialised FiLM ignores the conditions until trained
    h, mask = m1.pad([np.array([0, 1, 2]), np.array([3])], a)
    pooled = model.pool(h, mask)
    assert torch.allclose(pooled[0], a[:3].mean(0), atol=1e-5)
    assert torch.allclose(pooled[1], a[3], atol=1e-5)


def test_ensemble_scores_are_mean_cosine():
    mz, inten, prec = _spectra()
    members = [m1.ConditionedRetriever(n_bins=500, nl_bins=200, width=w, depth=2, emb=16).eval() for w in (32, 48)]
    for k, m in enumerate(members):  # make the members differ and FiLM non-trivial
        torch.manual_seed(k)
        torch.nn.init.normal_(m.cond[-1].weight, std=0.1)
    ens = m1.RetrieverEnsemble(members).eval()
    args = (torch.as_tensor(mz), torch.as_tensor(inten), torch.as_tensor(prec), torch.zeros(len(mz), dtype=torch.long),
            torch.rand(len(mz), 4))
    sets = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
    bits = np.packbits(np.random.default_rng(0).integers(0, 2, (7, m1.FP_BITS), dtype=np.uint8), axis=1)
    with torch.no_grad():
        q = m1.query_vectors(ens, sets, ens.spectra(*args), "cpu")
        _, mat = m1.molecule_vectors(ens, bits, np.arange(7), "cpu")
        want = np.mean([m1.query_vectors(m, sets, m.spectra(*args), "cpu")
                        @ m1.molecule_vectors(m, bits, np.arange(7), "cpu")[1].T for m in members], axis=0)
    assert q.shape == (3, 32) and np.allclose(q @ mat.T, want, atol=1e-5)


def test_negatives_stay_in_window_and_skip_positive():
    rng = np.random.default_rng(0)
    neg = m1.sample_negatives(rng, pos=[5, 0], lo=[3, 0], hi=[9, 1], n_neg=50, n_pool=100)
    assert ((neg[0] >= 3) & (neg[0] < 9) & (neg[0] != 5)).all()
    assert (neg[1] != 0).all()  # empty window -> random structures, never the positive


def test_flagfree_conditions():
    c = m1.condition_matrix_flagfree([20.0, np.nan], ["positive", "negative"])
    assert np.allclose(c, [[0.2, 0.0, 1.0], [0.0, 1.0, 0.0]])
    model = m1.ConditionedRetriever(n_bins=200, nl_bins=100, width=32, depth=2, emb=16, n_cond=3)
    mz, inten, prec = _spectra()
    out = model.spectra(torch.as_tensor(mz), torch.as_tensor(inten), torch.as_tensor(prec),
                        torch.zeros(len(mz), dtype=torch.long), torch.zeros(len(mz), 3))
    assert out.shape == (len(mz), 32)


def test_window_negatives_isomers_first_masked_and_banned():
    rng = np.random.default_rng(0)
    pool_mass = np.array([100.0] * 5 + [100.0005] * 40 + [100.001] * 3)  # rows 0-4 isomers of row 2
    banned = np.zeros(len(pool_mass), dtype=bool)
    banned[3] = True
    pos = np.array([2, 46])
    lo, hi = np.array([0, 0]), np.array([48, 48])
    ilo, ihi = m1.isomer_bounds(pool_mass, pos)
    assert list(ilo) == [0, 45] and list(ihi) == [5, 48]
    neg, valid = m1.window_negatives(rng, pos, lo, hi, ilo, ihi, n_neg=20, n_iso=4, banned=banned)
    for i in range(2):
        v = neg[i][valid[i]]
        assert len(v) == len(set(v)) and pos[i] not in v and 3 not in v
        assert ((v >= lo[i]) & (v < hi[i])).all()
    assert set(neg[0][valid[0]]) >= {0, 1, 4} or len(set(neg[0][valid[0]]) & {0, 1, 4}) >= 2  # isomers drawn first
    # a small window is taken whole: 3 structures -> the 2 others, the rest masked
    neg, valid = m1.window_negatives(rng, [46], [45], [48], [45], [48], n_neg=8)
    assert sorted(neg[0][valid[0]]) == [45, 47] and valid[0].sum() == 2
    # an empty window gives no negatives (no random structures from other masses)
    neg, valid = m1.window_negatives(rng, [0], [0], [1], [0], [1], n_neg=8)
    assert not valid.any()


def test_augment_keeps_padding_and_bias_starts_at_zero():
    torch.manual_seed(0)
    mz = torch.tensor([[100.0, 200.0, 0.0]])
    inten = torch.tensor([[1.0, 0.5, 0.0]])
    a_mz, a_in = m1.augment_peaks(mz, inten, drop=0.0, ppm=5.0, log_sigma=0.2)
    assert a_in[0, 2] == 0 and a_mz[0, 2] == 0
    assert abs(float(a_mz[0, 0]) - 100.0) <= 100.0 * 5e-6 + 1e-6
    assert (m1.augment_peaks(mz, inten, drop=1.0)[1] == 0).all()
    bias = m1.ProvenanceBias()
    assert (bias(torch.tensor([0, 1]), torch.tensor([[0, 3], [1, 2]])) == 0).all()


def test_bernoulli_loglik_prefers_matching_bits():
    p = np.array([0.9, 0.9, 0.1, 0.1])
    cands = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]])
    ll = m1.bernoulli_loglik(p, cands)
    assert ll[0] > ll[2] > ll[1]


def test_window_scores_and_fusion():
    pool_mass = np.array([100.0, 100.0005, 200.0, 200.001, 300.0])
    pool_fp = np.packbits(np.eye(5, m1.FP_BITS, dtype=np.uint8), axis=1)
    masses = pd.Series([100.0002, 200.0005], index=["a", "b"])
    probs = np.full((2, m1.FP_BITS), 0.01)
    probs[0, 1], probs[1, 2] = 0.99, 0.99
    w = m1.window_loglik(pool_fp, pool_mass, masses, probs, ppm=10)
    assert list(w["a"][0]) == [0, 1] and w["a"][1].argmax() == 1
    assert list(w["b"][0]) == [2, 3] and w["b"][1].argmax() == 0
    fused = m1.zfuse([w, w], [1.0, 0.0])
    assert np.allclose(fused["a"][1], (w["a"][1] - w["a"][1].mean()) / (w["a"][1].std() + 1e-6))


def test_lineup_features():
    f = m1.lineup_features("m2", [0.2, 0.9, 0.5], ["C6H6", "C6H6", "C7H8"])
    assert list(f.columns) == m1.feature_names("m2")
    assert f.m2_rank.tolist() == [3.0, 1.0, 2.0]
    assert f.m2_iso_gap.tolist() == pytest.approx([-0.7, 0.0, 0.0])


def test_retriever_learns_toy_task():
    """Four structures with distinct masses and spectra: a few steps must lift MRR above chance."""
    rng = np.random.default_rng(0)
    n_struct, per = 4, 6
    pool_mass = np.array([100.0, 150.0, 200.0, 250.0])
    bits = np.zeros((n_struct, m1.FP_BITS), dtype=np.uint8)
    for i in range(n_struct):
        bits[i, i * 50:(i + 1) * 50] = 1
    pool_fp = np.packbits(bits, axis=1)
    mz = np.zeros((n_struct * per, 8), np.float32)
    inten = np.zeros_like(mz)
    for i in range(n_struct):
        for j in range(per):
            r = i * per + j
            mz[r, :4] = 50 + 20 * i + np.arange(4) * 7 + rng.normal(0, 0.01, 4)
            inten[r, :4] = rng.uniform(0.5, 1, 4)
    spec = {"mz": mz, "intensity": inten, "precursor": np.repeat(pool_mass + 1.007, per).astype(np.float32),
            "adduct": np.zeros(len(mz), np.int64), "cond": np.zeros((len(mz), 4), np.float32)}
    keys = [f"k{i}" for i in range(n_struct)]
    groups = {k: np.arange(i * per, (i + 1) * per) for i, k in enumerate(keys)}
    model = m1.ConditionedRetriever(n_bins=300, nl_bins=100, width=64, depth=2, emb=32, dropout=0.0)

    def score(mdl):
        c = spec["cond"][:, :mdl.n_cond]
        H = m1.spectrum_vectors(mdl, spec["mz"], spec["intensity"], spec["precursor"], spec["adduct"], c, "cpu")
        q = m1.query_vectors(mdl, [groups[k] for k in keys], H, "cpu")
        _, mat = m1.molecule_vectors(mdl, pool_fp, np.arange(n_struct), "cpu")
        sims = q @ mat.T
        ranks = (sims > np.diag(sims)[:, None]).sum(1) + 1
        return float((1.0 / ranks).mean())

    model, hist = m1.train_retriever(model, spec, groups, keys, {k: i for i, k in enumerate(keys)}, pool_fp, pool_mass,
                                     "cpu", epochs=60, batch=4, n_neg=2, lr=2e-3, ppm=10.0, max_minutes=5,
                                     score_fn=score, log=lambda r: None)
    assert hist.val_mrr.max() > 0.75  # chance is about 0.52

    # Arch 3 options: flag-free conditions, window negatives, augmentation, CE dropout, provenance bias
    spec3 = dict(spec, cond=np.zeros((len(mz), 3), np.float32))
    model3 = m1.ConditionedRetriever(n_bins=300, nl_bins=100, width=64, depth=2, emb=32, dropout=0.0, n_cond=3)
    bias = m1.ProvenanceBias()
    model3, hist3 = m1.train_retriever(model3, spec3, groups, keys, {k: i for i, k in enumerate(keys)}, pool_fp,
                                       pool_mass, "cpu", epochs=60, batch=4, n_neg=3, lr=2e-3, ppm=10.0, max_minutes=5,
                                       score_fn=score, log=lambda r: None, n_iso=2, banned=np.zeros(4, bool),
                                       augment={"drop": 0.1, "ppm": 5.0, "log_sigma": 0.2}, ce_drop=0.15, bias=bias,
                                       q_tims=np.zeros(len(mz)), prov=np.array([0, 1, 2, 3]))
    assert hist3.val_mrr.max() > 0.75


def test_read_row_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({"collision_energy_ev": [[10.0, 30.0], [], None, [40.0]],
                      "instrument_type": ["timsTOF", "Orbitrap", "QTOF", "timsTOF"]})
    path = tmp_path / "t.parquet"
    pq.write_table(table, path, row_group_size=2)
    out = m1.read_row_columns(path, [3, 0, 2], ["collision_energy_ev", "instrument_type", "missing_col"])
    ce = pd.to_numeric(pd.Series(out["collision_energy_ev"]), errors="coerce").to_numpy()
    assert ce[0] == 40.0 and ce[1] == 20.0 and np.isnan(ce[2])
    assert list(out["instrument_type"]) == ["timsTOF", "timsTOF", "QTOF"]
    assert pd.isna(out["missing_col"]).all()


def test_arch4_stratified_negatives_and_batches():
    rng = np.random.default_rng(0)
    pool_mass = np.full(30, 100.0)
    stratum = np.array([0] * 10 + [1] * 10 + [2] * 10)
    pos = np.array([2, 25])
    lo, hi = np.array([0, 0]), np.array([30, 30])
    ilo, ihi = m1.isomer_bounds(pool_mass, pos)
    neg, valid = m1.window_negatives(rng, pos, lo, hi, ilo, ihi, n_neg=6, n_iso=3, stratum=stratum)
    assert neg.shape == (2, 6)
    for i in range(2):
        v = neg[i][valid[i]]
        assert len(v) and (stratum[v] == stratum[pos[i]]).all() and pos[i] not in v and len(set(v)) == len(v)
    anchors = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    bs = m1.stratum_batches(rng, rng.permutation(9), anchors, 2)
    assert all(len(set(anchors[b])) == 1 and len(b) == 2 for b in bs) and len(bs) == 1 + 1 + 2


def test_arch4_restyle_keeps_shape_padding_and_sets_ce():
    torch.manual_seed(0)
    mz = torch.tensor([[100.0, 200.0, 0.0, 0.0], [120.0, 180.0, 210.0, 0.0]])
    inten = torch.tensor([[1.0, 0.25, 0.0, 0.0], [1.0, 0.5, 0.3, 0.0]])
    cond = torch.zeros(2, 3)
    cond[:, 1] = 1.0
    sel = torch.tensor([True, False])
    r_mz, r_in, r_c = m1.restyle_peaks(mz, inten, torch.tensor([300.0, 300.0]), cond, sel, lam=50.0, gamma=0.5,
                                       ppm=8.0, ce_values=np.array([0.3]))
    assert r_mz.shape == mz.shape and r_in.shape == inten.shape
    assert torch.equal(r_mz[1], mz[1]) and torch.equal(r_in[1], inten[1]) and torch.equal(r_c[1], cond[1])
    assert ((r_in[0] == 0) == (r_mz[0] == 0)).all()
    assert abs(float(r_c[0, 0]) - 0.3) < 1e-6 and float(r_c[0, 1]) == 0.0
    assert float(r_in[0].max()) == pytest.approx(1.0)
    assert float(np.sort(r_in[0].numpy())[-2]) >= 0.5 - 1e-6  # 0.25 ** 0.5, or a borrowed peak below the base


def test_arch4_stats_zfuse_natural_features_and_spearman():
    mz, inten, prec = _spectra()
    st = m1.input_stats(mz, inten, prec)
    assert st.shape == (6, len(m1.STAT_NAMES)) and (st[:, 0] == 7).all()
    assert m1.stats_distance(st, st) == 0.0
    keep = np.array([True, True, False, True])
    w = {"a": (np.arange(4), np.array([1.0, 2.0, 100.0, 3.0]))}
    z = m1.masked_zfuse([w], [1.0], keep)["a"][1]
    assert abs(z[keep].mean()) < 1e-9 and z[2] > 10
    f = m1.natural_features("x", [0.1, 0.9, 0.5, 0.3], [True, False, True, True])
    assert list(f.columns) == m1.natural_feature_names("x")
    assert np.isnan(f.x_nrank[1]) and f.x_nrank[2] == 1 and f.x_ngap[2] == 0 and f.x_ngap[0] == pytest.approx(-0.4)
    probe = np.arange(10, dtype=float)
    win = {"m": (np.arange(10), np.arange(10, dtype=float))}
    assert m1.spearman_by_window(win, probe, np.ones(10, bool)) == pytest.approx(1.0)
    assert np.isnan(m1.spearman_by_window(win, probe, np.zeros(10, bool)))


def test_arch4_training_options_run():
    rng = np.random.default_rng(1)
    n_struct, per = 4, 4
    pool_mass = np.array([100.0, 100.0, 150.0, 150.0])
    bits = np.zeros((n_struct, m1.FP_BITS), dtype=np.uint8)
    for i in range(n_struct):
        bits[i, i * 50:(i + 1) * 50] = 1
    pool_fp = np.packbits(bits, axis=1)
    mz = np.zeros((n_struct * per, 8), np.float32)
    inten = np.zeros_like(mz)
    for i in range(n_struct):
        for j in range(per):
            mz[i * per + j, :4] = 50 + 20 * i + np.arange(4) * 7
            inten[i * per + j, :4] = rng.uniform(0.5, 1, 4)
    spec = {"mz": mz, "intensity": inten, "precursor": np.repeat(pool_mass + 1.007, per).astype(np.float32),
            "adduct": np.zeros(len(mz), np.int64), "cond": np.zeros((len(mz), 3), np.float32)}
    keys = [f"k{i}" for i in range(n_struct)]
    groups = {k: np.arange(i * per, (i + 1) * per) for i, k in enumerate(keys)}
    model = m1.ConditionedRetriever(n_bins=300, nl_bins=100, width=32, depth=1, emb=16, dropout=0.0, n_cond=3)
    stratum = np.array([0, 2, 0, 2])
    rows = np.repeat(stratum == 2, per)
    model, hist = m1.train_retriever(model, spec, groups, keys, {k: i for i, k in enumerate(keys)}, pool_fp, pool_mass,
                                     "cpu", epochs=3, batch=2, n_neg=3, ppm=10.0, max_minutes=2, log=lambda r: None,
                                     n_iso=2, banned=np.zeros(4, bool), stratum=stratum,
                                     restyle={"rows": rows, "p": 1.0, "lam": 3.0, "gamma": 1.2, "ce": np.array([0.3])})
    assert len(hist) == 3 and np.isfinite(hist.train_nce).all()
