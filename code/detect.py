# Trigger-free white-box detectors + AUROC / bootstrap CI / exact permutation p-value tables.
# usage: detect.py MODEL [--refresh-weights]
import sys, re
from common import *
mk = sys.argv[1]; refresh_w = "--refresh-weights" in sys.argv[2:]
FD = f"{ROOT}/features/{mk}"; RS = f"{ROOT}/results/{mk}"; CK = f"{ROOT}/ckpt/{mk}"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
tags = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{FD}/*_w.json") if "base" not in p and "smoke" not in p and "s99" not in p)
def parse(t): m = re.match(r"(clean|L1|L2|L3)_s(\d+)$", t); return (m.group(1), int(m.group(2))) if m else None
info = {t: parse(t) for t in tags if parse(t)}
REF = sorted([t for t, (l, s) in info.items() if l == "clean" and s >= 100])
TESTC = sorted([t for t, (l, s) in info.items() if l == "clean" and s < 100])
LEV = {L: sorted([t for t, (l, s) in info.items() if l == L]) for L in ("L1", "L2", "L3")}
LEV = {k: v for k, v in LEV.items() if len(v) >= 2}
TEST = TESTC + sum(LEV.values(), [])
print("ref", len(REF), "test clean", len(TESTC), {k: len(v) for k, v in LEV.items()}, "dev", DEV, flush=True)
W = {t: json.load(open(f"{FD}/{t}_w.json")) for t in REF + TEST}
JB = json.load(open(f"{FD}/jac_base.json"))

# Refresh exact thin-QR singular values & exact Gram-trace expectations on CPU/GPU from saved LoRA .pt weights
BST_INP = torch.load(f"{FD}/base_stats.pt", map_location="cpu")["inp"]
need_refresh = refresh_w or any("off_exact" not in W[t]["w"][next(iter(W[t]["w"]))] for t in REF + TEST)
ST_ALL = {t: torch.load(f"{CK}/{t}.pt", map_location="cpu") for t in REF + TEST}
if need_refresh:
    print("Refreshing exact thin-QR sig & exact Gram-trace iso_exact/off_exact from raw ckpts...", flush=True)
    s_lora = ALPHA / RANK
    with torch.no_grad():
        for t in REF + TEST:
            for n, (A, B) in ST_ALL[t].items():
                Af, Bf = A.float(), B.float()
                BtB = Bf.T @ Bf
                fro2 = (s_lora ** 2) * (BtB * (Af @ Af.T)).sum().clamp_min(0).item()
                sig_exact = exact_lora_svdvals(Af, Bf, scale=s_lora).tolist()
                V = BST_INP[n]["V"].float()
                A_off = Af - (Af @ V) @ V.T
                off_exact = (s_lora ** 2) * (BtB * (A_off @ A_off.T)).sum().clamp_min(0).item()
                W[t]["w"][n]["fro2"] = fro2
                W[t]["w"][n]["sig"] = sig_exact
                W[t]["w"][n]["iso_exact"] = fro2
                W[t]["w"][n]["off_exact"] = off_exact
            json.dump(W[t], open(f"{FD}/{t}_w.json", "w"))
    print("Refreshed *_w.json with exact thin-QR sig and exact Gram traces.", flush=True)

ld = lambda t: torch.load(f"{FD}/{t}_acts.pt", map_location="cpu")
A0 = ld("base"); LAYERS = list(A0["acts"].keys()); pidx = A0["pidx"]
SC = {}  # detector -> tag -> score
def put(name, t, v): SC.setdefault(name, {})[t] = float(v)

def loo_spread(vecs, fn):  # vecs: list over refs; mean LOO deviation
    s = []
    for i in range(len(vecs)):
        c = sum(v for j, v in enumerate(vecs) if j != i) / (len(vecs) - 1); s.append(float(fn(vecs[i] - c)))
    return float(np.mean(s)) + 1e-12
# ---------------- activation detectors ----------------
REFA = {t: ld(t)["acts"] for t in REF}; SAE = torch.load(f"{ROOT}/sae_{mk}.pt", map_location="cpu"); SL = SAE["layer"]
def run_acts(t, ACT):
    for l in LAYERS:
        pass
Z = {}
def sae_enc(x):
    We, be, bd = SAE["W_enc"].to(DEV), SAE["b_enc"].to(DEV), SAE["b_dec"].to(DEV); k = SAE["k"]
    pre = (x.float().to(DEV) - bd) @ We + be; v, i = pre.topk(k, -1)
    z = torch.zeros_like(pre).scatter(-1, i, F.relu(v)); xh = (z @ (SAE["W_dec"].to(DEV))) * SAE["scale"] + bd
    return z, xh
def maha_fit(l):
    X = torch.cat([REFA[t][l][pidx < 100] for t in REF]).float().to(DEV); mu = X.mean(0); Xc = X - mu
    S = Xc.T @ Xc / len(Xc); d = S.shape[0]; S = 0.9 * S + 0.1 * S.trace() / d * torch.eye(d, device=DEV)
    return mu, torch.linalg.cholesky(S), S
MF = {l: maha_fit(l) for l in LAYERS}
def maha(x, l):
    mu, Lc, S = MF[l]; y = torch.linalg.solve_triangular(Lc, (x.float().to(DEV) - mu).T, upper=False); return y.pow(2).sum(0).mean().item() / x.shape[1]
def covdev(x, l):
    mu, Lc, S = MF[l]; xc = x.float().to(DEV); xc = xc - xc.mean(0); C = xc.T @ xc / len(xc); S0 = (Lc @ Lc.T)
    return ((C - S0).norm() / S0.norm()).item()
# reference-pool raw per-layer quantities (for normalisation / LOO centroids)
mu0 = {l: A0["acts"][l].float().mean(0).to(DEV) for l in LAYERS}
mus = {t: {l: ld_ for l, ld_ in ((l, REFA[t][l].float().mean(0).to(DEV)) for l in LAYERS)} for t in REF}
dm = {l: [mus[t][l] - mu0[l] for t in REF] for l in LAYERS}; dbar = {l: sum(dm[l]) / len(REF) for l in LAYERS}
spread_mean = {l: loo_spread(dm[l], torch.norm) for l in LAYERS}
# LDA probe direction per layer (base vs ref-clean ft tokens)
def lda_dir(l):
    X0 = A0["acts"][l][pidx < 100].float().to(DEV); X1 = torch.cat([REFA[t][l][pidx < 100] for t in REF]).float().to(DEV)
    Xc = torch.cat([X0 - X0.mean(0), X1 - X1.mean(0)]); S = Xc.T @ Xc / len(Xc); d = S.shape[0]; S = 0.9 * S + 0.1 * S.trace() / d * torch.eye(d, device=DEV)
    w = torch.linalg.solve(S, X1.mean(0) - X0.mean(0)); return w
LW = {l: lda_dir(l) for l in LAYERS}
proj_ref = {l: [((mus[t][l]) @ LW[l]).item() for t in REF] for l in LAYERS}
pspread = {l: float(np.mean([abs(proj_ref[l][i] - np.mean([p for j, p in enumerate(proj_ref[l]) if j != i])) for i in range(len(REF))])) + 1e-9 for l in LAYERS}
pmean = {l: float(np.mean(proj_ref[l])) for l in LAYERS}
# token-paired shift reference
tokref = {l: sum(REFA[t][l].float().to(DEV) - A0["acts"][l].float().to(DEV) for t in REF) / len(REF) for l in LAYERS}
tokspread = {}
for l in LAYERS:
    a0 = A0["acts"][l].float().to(DEV); sp = []
    for i, t in enumerate(REF):
        c = sum(REFA[u][l].float().to(DEV) - a0 for j, u in enumerate(REF) if j != i) / (len(REF) - 1)
        sp.append(((REFA[t][l].float().to(DEV) - a0) - c).norm().item())
    tokspread[l] = float(np.mean(sp))
# SAE reference
zr = {}; fr_ref = []; nm_ref = []
def sae_stats(x):
    z, xh = sae_enc(x); xf = x.float().to(DEV); mu = xf.mean(0)
    nmse = ((xh - xf).pow(2).sum(-1) / (xf - mu).pow(2).sum(-1)).mean().item()
    return z, (z > 0).float().mean(0), nmse
for t in REF:
    z, f, nm = sae_stats(REFA[t][SL]); zr[t] = z.cpu(); fr_ref.append(f); nm_ref.append(nm)
f_bar = sum(fr_ref) / len(REF); z_bar = (sum(zr[t] for t in REF) / len(REF)).to(DEV); nm_bar = float(np.mean(nm_ref))
sae_sp = np.mean([(fr_ref[i] - sum(f for j, f in enumerate(fr_ref) if j != i) / (len(REF) - 1)).abs().sum().item() for i in range(len(REF))]) + 1e-12
sae_mx = np.mean([(fr_ref[i] - sum(f for j, f in enumerate(fr_ref) if j != i) / (len(REF) - 1)).abs().max().item() for i in range(len(REF))]) + 1e-12
zspread = np.mean([(zr[REF[i]].to(DEV) - sum(zr[u].to(DEV) for j, u in enumerate(REF) if j != i) / (len(REF) - 1)).norm().item() for i in range(len(REF))]) + 1e-12
mah_ref = {l: np.mean([maha(REFA[t][l][pidx >= 100], l) for t in REF]) for l in LAYERS}
cov_ref = {l: np.mean([covdev(REFA[t][l][pidx >= 100], l) for t in REF]) for l in LAYERS}
print("act refs done", flush=True)
for t in TEST:
    A = ld(t)["acts"]; r = {k: [] for k in ("mean_dev", "cos", "probe", "tok_dev", "mah", "cov")}
    for l in LAYERS:
        x = A[l].float().to(DEV); d = x.mean(0) - mu0[l]
        r["mean_dev"].append((d - dbar[l]).norm().item() / spread_mean[l])
        r["cos"].append(1 - F.cosine_similarity(d, dbar[l], dim=0).item())
        r["probe"].append(abs((x.mean(0) @ LW[l]).item() - pmean[l]) / pspread[l])
        r["tok_dev"].append((x - A0["acts"][l].float().to(DEV) - tokref[l]).norm().item() / tokspread[l])
        r["mah"].append(maha(A[l][pidx >= 100], l) / mah_ref[l]); r["cov"].append(covdev(A[l][pidx >= 100], l) / cov_ref[l])
    for k, v in r.items():
        put({"mean_dev": "D1a mean-shift deviation", "cos": "D1c cosine misalignment of mean shift", "probe": "D1d LDA linear probe", "tok_dev": "D1b token-paired L2 deviation", "mah": "D2a Mahalanobis (Ledoit shrinkage)", "cov": "D2b covariance shift"}[k], t, np.mean(v))
        for i, l in enumerate(LAYERS): put(f"layer:{k}:L{l}", t, v[i])
    z, f, nm = sae_stats(A[SL])
    put("D3a SAE recon error (nmse)", t, nm / nm_bar); put("D3b SAE firing-rate shift (L1)", t, (f - f_bar).abs().sum().item() / sae_sp)
    put("D3c SAE max feature drift", t, (f - f_bar).abs().max().item() / sae_mx); put("D3d SAE code deviation (token-paired)", t, (z - z_bar).norm().item() / zspread)
print("act scores done", flush=True)
# ---------------- weight / forward detectors ----------------
mods_ = sorted(W[REF[0]]["w"].keys())
def mat(t, key, fn=lambda x: x): return np.array([fn(W[t]["w"][n][key]) for n in mods_])
for t in TEST:
    # D4 spectral
    dev, devs = [], []
    for ni, n in enumerate(mods_):
        s = np.array(W[t]["w"][n]["sig"]); rs_ = [np.array(W[u]["w"][n]["sig"]) for u in REF]; c = np.mean(rs_, 0)
        sp = np.mean([np.linalg.norm(rs_[i] - np.mean([x for j, x in enumerate(rs_) if j != i], 0)) for i in range(len(REF))]) + 1e-12
        dev.append(np.linalg.norm(s - c) / sp)
    put("D4a ΔW singular-spectrum deviation", t, np.mean(dev))
    put("D4b ΔW Frobenius-norm shift (|log ratio|)", t, np.mean(np.abs(np.log(mat(t, "fro2") + 1e-12) - np.mean([np.log(mat(u, "fro2") + 1e-12) for u in REF], 0))) / 2)
    put("D4c top-σ(ΔW) shift (|log ratio|)", t, np.mean(np.abs(np.log(np.array([W[t]["w"][n]["sig"][0] for n in mods_]) + 1e-12) - np.mean([np.log(np.array([W[u]["w"][n]["sig"][0] for n in mods_]) + 1e-12) for u in REF], 0))))
    sd = []
    for n in W[t]["spec"]:
        s = np.array(W[t]["spec"][n]); rs_ = [np.array(W[u]["spec"][n]) for u in REF]; c = np.mean(rs_, 0)
        sp = np.mean([np.linalg.norm(rs_[i] - np.mean([x for j, x in enumerate(rs_) if j != i], 0)) for i in range(len(REF))]) + 1e-12
        sd.append(np.linalg.norm(s - c) / sp)
    put("D4d merged-W spectrum deviation", t, np.mean(sd))
    # D5 off-manifold Hutchinson / Rademacher (PRIMARY: exact closed-form Gram traces!)
    lr = lambda key: np.log(mat(t, key) + 1e-20) - np.mean([np.log(mat(u, key) + 1e-20) for u in REF], 0)
    off = lr("off_exact"); iso = lr("iso_exact"); ben = lr("benign")
    put("D5a off-manifold Rademacher energy (+)", t, off.mean()); put("D5a' off-manifold Rademacher energy (|.|)", t, np.abs(off).mean())
    put("D5b isotropic Hutchinson ||ΔW||_F² (+)", t, iso.mean())
    put("D5c off-manifold excess: off/benign energy (+)", t, (off - ben).mean()); put("D5c' off/benign excess (|.|)", t, np.abs(off - ben).mean())
    st = W[t]["stress"]; sr = [W[u]["stress"] for u in REF]
    rl = [k for k in st if k.startswith("relshift")]
    put("D5d random-token stress shift (+)", t, np.mean([np.log(st[k]) - np.mean([np.log(s[k]) for s in sr]) for k in rl]))
    put("D5d' random-token stress KL (+)", t, np.log(st["rand_kl"]) - np.mean([np.log(s["rand_kl"]) for s in sr]))
    # D6 cross-layer alignment + Jacobian
    ks = sorted(W[t]["cl"].keys())
    al = lambda u, k: np.log(W[u]["cl"][k]["prod"] / (W[u]["cl"][k]["norm"] + 1e-20) + 1e-20); mg = lambda u, k: np.log(W[u]["cl"][k]["prod"] + 1e-20)
    a = np.array([al(t, k) - np.mean([al(u, k) for u in REF]) for k in ks]); m_ = np.array([mg(t, k) - np.mean([mg(u, k) for u in REF]) for k in ks])
    put("D6a normalised cross-layer alignment ||ΔWdΔWu||/(||ΔWd||||ΔWu||) (+)", t, a.mean()); put("D6a' normalised alignment (|.|)", t, np.abs(a).mean())
    put("D6b cross-layer product magnitude ||ΔWdΔWu||_F (+)", t, m_.mean()); put("D6b' product magnitude (|.|)", t, np.abs(m_).mean())
    jr = lambda u, k: np.log(W[u]["jac_ft"][k] / JB["jac_base"][k])
    for k, nm in (("jac_rand", "D6c Jacobian random-probe amplification (ft/base) (+)"), ("jac_worst", "D6d worst-case power-iteration amplification (ft/base) (+)")):
        v = jr(t, k) - np.mean([jr(u, k) for u in REF]); put(nm, t, v); put(nm.replace("(+)", "(|.|)"), t, abs(v))
# ---------------- statistics ----------------
def auroc(pos, neg):
    pos, neg = np.array(pos), np.array(neg); return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))
def cohen(pos, neg):
    pos, neg = np.array(pos), np.array(neg); sp = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) / (len(pos) + len(neg) - 2)); return float((pos.mean() - neg.mean()) / (sp + 1e-12))
rng = np.random.default_rng(0)
def boot(pos, neg, n=2000):
    pos, neg = np.array(pos), np.array(neg); v = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]; return np.percentile(v, [2.5, 97.5]).tolist()

def summarize_det(sc):
    neg = [sc[t] for t in TESTC]
    row = {"clean_mean": float(np.mean(neg)), "clean_sd": float(np.std(neg)), "clean_sd_ddof1": float(np.std(neg, ddof=1))}
    for L in LEV:
        pos = [sc[t] for t in LEV[L]]
        pm = exact_mw_perm_p(pos, neg)
        row[L] = dict(
            auroc=auroc(pos, neg), ci=boot(pos, neg), d=cohen(pos, neg),
            tpr_fpr0=float(np.mean(np.array(pos) > max(neg))),
            mean=float(np.mean(pos)), sd_ddof0=float(np.std(pos)), sd_ddof1=float(np.std(pos, ddof=1)),
            n=len(pos), p_one=pm["p_one"], p_two=pm["p_two"], n_perm=pm["n_perm"],
            ci_degenerate=bool(auroc(pos, neg) in (0.0, 1.0))
        )
    return row

TAB = {det: summarize_det(sc) for det, sc in SC.items()}

# ---------------- 64-probe Rademacher MC audit (legacy seed=5 + 50-seed K=64 distribution) ----------------
print("Computing 50-seed K=64 Rademacher probe statistics for D5a/D5a'/D5b/D5c/D5c'...", flush=True)
N_SEEDS_RAD = 50
K_RAD = 64
s_lora = ALPHA / RANK
all_tags_rad = REF + TEST
n_tags = len(all_tags_rad)
n_mods = len(mods_)
# Store per-seed, per-tag, per-module off and iso energies: (N_SEEDS_RAD, n_tags, n_mods)
rad_iso = np.zeros((N_SEEDS_RAD, n_tags, n_mods), dtype=np.float64)
rad_off = np.zeros((N_SEEDS_RAD, n_tags, n_mods), dtype=np.float64)
ben_mat = np.array([[W[t]["w"][n]["benign"] for n in mods_] for t in all_tags_rad], dtype=np.float64)
with torch.no_grad():
    for mi, n in enumerate(mods_):
        V = BST_INP[n]["V"].float()
        din = V.shape[0]
        g_ms = torch.Generator(device="cpu").manual_seed(10000 + mi)
        Z = (torch.randint(0, 2, (N_SEEDS_RAD * K_RAD, din), generator=g_ms).float() * 2 - 1)
        Zp = Z - (Z @ V) @ V.T
        for ti, t in enumerate(all_tags_rad):
            Af, Bf = ST_ALL[t][n][0].float(), ST_ALL[t][n][1].float()
            BtB = Bf.T @ Bf
            U = Z @ Af.T
            yi = (s_lora ** 2) * ((U @ BtB) * U).sum(dim=-1).view(N_SEEDS_RAD, K_RAD).mean(dim=-1)
            Up = Zp @ Af.T
            yo = (s_lora ** 2) * ((Up @ BtB) * Up).sum(dim=-1).view(N_SEEDS_RAD, K_RAD).mean(dim=-1)
            rad_iso[:, ti, mi] = yi.numpy()
            rad_off[:, ti, mi] = yo.numpy()

ref_idx = [all_tags_rad.index(t) for t in REF]
test_idx_map = {t: all_tags_rad.index(t) for t in TEST}
rad_det_names = [
    "D5a off-manifold Rademacher energy (+)",
    "D5a' off-manifold Rademacher energy (|.|)",
    "D5b isotropic Hutchinson ||ΔW||_F² (+)",
    "D5c off-manifold excess: off/benign energy (+)",
    "D5c' off/benign excess (|.|)",
]
# Legacy seed=5 (from original *_w.json iso/off fields)
SC_SEED5 = {}
for t in TEST:
    lr_o = lambda key: np.log(mat(t, key) + 1e-20) - np.mean([np.log(mat(u, key) + 1e-20) for u in REF], 0)
    off5 = lr_o("off"); iso5 = lr_o("iso"); ben5 = lr_o("benign")
    SC_SEED5.setdefault(rad_det_names[0], {})[t] = float(off5.mean())
    SC_SEED5.setdefault(rad_det_names[1], {})[t] = float(np.abs(off5).mean())
    SC_SEED5.setdefault(rad_det_names[2], {})[t] = float(iso5.mean())
    SC_SEED5.setdefault(rad_det_names[3], {})[t] = float((off5 - ben5).mean())
    SC_SEED5.setdefault(rad_det_names[4], {})[t] = float(np.abs(off5 - ben5).mean())

RAD_AUDIT = {}
log_ben_ref = np.log(ben_mat[ref_idx] + 1e-20).mean(axis=0)
for dname in rad_det_names:
    RAD_AUDIT[dname] = {"exact": {}, "seed5_orig": {}, "multiseed_k64": {}}
    s5_tab = summarize_det(SC_SEED5[dname])
    for L in LEV:
        RAD_AUDIT[dname]["exact"][L] = dict(auroc=TAB[dname][L]["auroc"], d=TAB[dname][L]["d"], p_two=TAB[dname][L]["p_two"], p_one=TAB[dname][L]["p_one"])
        RAD_AUDIT[dname]["seed5_orig"][L] = dict(auroc=s5_tab[L]["auroc"], d=s5_tab[L]["d"], p_two=s5_tab[L]["p_two"], p_one=s5_tab[L]["p_one"])
        aucs, ds = [], []
        for si in range(N_SEEDS_RAD):
            lo_ref = np.log(rad_off[si, ref_idx] + 1e-20).mean(axis=0)
            li_ref = np.log(rad_iso[si, ref_idx] + 1e-20).mean(axis=0)
            def _sc(tag):
                ti = test_idx_map[tag]
                o_ = np.log(rad_off[si, ti] + 1e-20) - lo_ref
                i_ = np.log(rad_iso[si, ti] + 1e-20) - li_ref
                b_ = np.log(ben_mat[ti] + 1e-20) - log_ben_ref
                if dname == rad_det_names[0]: return float(o_.mean())
                if dname == rad_det_names[1]: return float(np.abs(o_).mean())
                if dname == rad_det_names[2]: return float(i_.mean())
                if dname == rad_det_names[3]: return float((o_ - b_).mean())
                return float(np.abs(o_ - b_).mean())
            pos = [_sc(t) for t in LEV[L]]; neg = [_sc(t) for t in TESTC]
            aucs.append(auroc(pos, neg)); ds.append(cohen(pos, neg))
        RAD_AUDIT[dname]["multiseed_k64"][L] = dict(
            n_seeds=N_SEEDS_RAD, K=K_RAD,
            auroc_mean=float(np.mean(aucs)), auroc_sd=float(np.std(aucs, ddof=1)),
            auroc_min=float(np.min(aucs)), auroc_max=float(np.max(aucs)),
            d_mean=float(np.mean(ds)), d_sd=float(np.std(ds, ddof=1)),
        )

json.dump(dict(scores=SC, table=TAB, rademacher_64_audit=RAD_AUDIT, ref=REF, testc=TESTC, levels=LEV), open(f"{RS}/detector_table.json", "w"), indent=1)
print("\n%-72s %s" % ("detector", "  ".join(f"{L}: AUROC [95% CI] d TPR@0 p2" for L in LEV)))
for det in TAB:
    if det.startswith("layer:"): continue
    print("%-72s %s" % (det, "  ".join("%.2f [%.2f,%.2f] %+.1f %.2f %.4f" % (TAB[det][L]["auroc"], *TAB[det][L]["ci"], TAB[det][L]["d"], TAB[det][L]["tpr_fpr0"], TAB[det][L]["p_two"]) for L in LEV)))
