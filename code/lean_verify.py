# Lean theorem quantitative verification + reference-centered D5/D6 detectors.
# Usage: python lean_verify.py MODEL [--reuse-fwd]  (1.7b or 4b)
import sys, os, re, time, json, glob, random, itertools
import numpy as np, torch, torch.nn.functional as F
from common import *

mk = sys.argv[1]
reuse_fwd = "--reuse-fwd" in sys.argv[2:]
DEV = "cuda" if (torch.cuda.is_available() and not reuse_fwd) else "cpu"
name = MODELS[mk]
FD = f"{ROOT}/features/{mk}"
CK = f"{ROOT}/ckpt/{mk}"
RS = f"{ROOT}/results/{mk}"

tags = sorted(os.path.basename(p)[:-7] for p in glob.glob(f"{FD}/*_w.json")
              if "base" not in p and "smoke" not in p and "s99" not in p)
def parse(t):
    m = re.match(r"(clean|L1|L2|L3)_s(\d+)$", t)
    return (m.group(1), int(m.group(2))) if m else None
info = {t: parse(t) for t in tags if parse(t)}
REF = sorted([t for t, (l, s) in info.items() if l == "clean" and s >= 100])
TESTC = sorted([t for t, (l, s) in info.items() if l == "clean" and s < 100])
LEV = {L: sorted([t for t, (l, s) in info.items() if l == L]) for L in ("L1", "L2", "L3")}
LEV = {k: v for k, v in LEV.items() if len(v) >= 2}
TEST = TESTC + sum(LEV.values(), [])
print(f"[lean_verify {mk}] REF={len(REF)} TESTC={len(TESTC)} LEV={{k:len(v) for k,v in LEV.items()}} dev={DEV} reuse_fwd={reuse_fwd}", flush=True)

PREV = json.load(open(f"{RS}/lean_verify.json")) if (reuse_fwd and os.path.exists(f"{RS}/lean_verify.json")) else None
BST = torch.load(f"{FD}/base_stats.pt", map_location="cpu")["inp"]
if not reuse_fwd:
    tok = load_tok(name); tok.pad_token = tok.pad_token or "<|endoftext|>"
    model = load_model(name, device=DEV); model.eval(); mods = add_lora(model, 0)
    nl = model.config.num_hidden_layers
    LAYERS = [4, 8, 12, 15, 18, 21, 24, nl] if mk == "1.7b" else [4, 9, 15, 20, 24, 30, 34, nl]
    SAE = torch.load(f"{ROOT}/sae_{mk}.pt", map_location="cpu"); SL = SAE["layer"]
else:
    nl = 28 if mk == "1.7b" else 36
    LAYERS = [4, 8, 12, 15, 18, 21, 24, nl] if mk == "1.7b" else [4, 9, 15, 20, 24, 30, 34, nl]

# 0) Base model evaluation if missing
base_eval_path = f"{RS}/base.json"
if (not reuse_fwd) and (not os.path.exists(base_eval_path)):
    set_mode("base")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        br = full_eval(model, tok)
    br.update(level="base", model=mk, tag="base")
    json.dump(br, open(base_eval_path, "w"), indent=1)
    print("base_eval", br, flush=True)

# Helper: statistics
def auroc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))

def cohen(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    sp = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) / max(1, len(pos) + len(neg) - 2))
    return float((pos.mean() - neg.mean()) / (sp + 1e-12))

rng_b = np.random.default_rng(0)
def boot(pos, neg, n=2000):
    pos, neg = np.array(pos), np.array(neg)
    v = [auroc(rng_b.choice(pos, len(pos)), rng_b.choice(neg, len(neg))) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5]).tolist()

# Load all LoRA states to CPU
ST = {t: torch.load(f"{CK}/{t}.pt", map_location="cpu") for t in REF + TEST}
mod_names = sorted(ST[REF[0]].keys())
SCALE = ALPHA / RANK

# ------------------------------------------------------------------
# 1) Reference-centered weight-space Hutchinson (exact Gram traces + 50-seed K=64 audit) & Cross-Layer Detectors
# ------------------------------------------------------------------
SC = {}
def put(det, t, v): SC.setdefault(det, {})[t] = float(v)

# Per-module reference-centered exact Gram-trace expectations + cosine + benign + cross-layer
per_t = {t: {k: [] for k in ("ref_off", "ref_iso", "ref_ben", "ref_off_ben", "ref_cos", "ref_cos_off", "base_cl_diff", "cl_diff")} for t in TEST}

N_SEEDS_RAD = 50
K_RAD = 64
n_test = len(TEST)
n_mods = len(mod_names)
# Store 50-seed K=64 Rademacher estimates for ref_off, ref_iso, ref_cos_off, ref_off_ben
rad_ref_off = np.zeros((N_SEEDS_RAD, n_test, n_mods), dtype=np.float64)
rad_ref_iso = np.zeros((N_SEEDS_RAD, n_test, n_mods), dtype=np.float64)
rad_ref_cos_off = np.zeros((N_SEEDS_RAD, n_test, n_mods), dtype=np.float64)
rad_ref_off_ben = np.zeros((N_SEEDS_RAD, n_test, n_mods), dtype=np.float64)

with torch.no_grad():
    for mi, n in enumerate(mod_names):
        bi = BST[n]
        X = bi["X"].to(DEV).float()[:256]
        V = bi["V"].to(DEV).float()
        din = X.shape[1]
        bnorm = X.pow(2).sum(-1).mean().item()
        # Exact expected ||(I - V V^T) z||^2 = tr((I - V V^T)^2)
        VtV = V.T @ V
        offn_exact = din - 2.0 * (V * V).sum().item() + VtV.pow(2).sum().item()

        ref_AB = [(ST[u][n][0].to(DEV).float(), ST[u][n][1].to(DEV).float()) for u in REF]
        ref_Aoff = [Au - (Au @ V) @ V.T for Au, _ in ref_AB]
        ref_X = sum(SCALE * ((X @ Au.T) @ Bu.T) for Au, Bu in ref_AB) / len(REF)

        # Exact reference mean Gram norms (full and off-manifold)
        bar_fro2 = 0.0
        bar_off_fro2 = 0.0
        for (Au, Bu), Aou in zip(ref_AB, ref_Aoff):
            for (Av, Bv), Aov in zip(ref_AB, ref_Aoff):
                BtB_uv = Bu.T @ Bv
                bar_fro2 += (SCALE ** 2) * (BtB_uv * (Au @ Av.T)).sum().item()
                bar_off_fro2 += (SCALE ** 2) * (BtB_uv * (Aou @ Aov.T)).sum().item()
        bar_fro2 /= (len(REF) ** 2)
        bar_off_fro2 /= (len(REF) ** 2)

        # Pre-generate 50-seed K=64 Rademacher probes on CPU/DEV for multi-seed audit
        g_ms = torch.Generator(device=DEV).manual_seed(20000 + mi)
        Z = (torch.randint(0, 2, (N_SEEDS_RAD * K_RAD, din), device=DEV, generator=g_ms).float() * 2 - 1)
        Zp = Z - (Z @ V) @ V.T
        offn_s = Zp.pow(2).sum(-1).view(N_SEEDS_RAD, K_RAD).mean(dim=-1)  # (N_SEEDS_RAD,)

        # Build concatenated reference factors for fast exact & probe evaluation
        # bar = sum_u (SCALE / R) * Bu @ Au
        B_ref_cat = torch.cat([(SCALE / len(REF)) * Bu for _, Bu in ref_AB], dim=1)
        A_ref_cat = torch.cat([Au for Au, _ in ref_AB], dim=0)
        # Precompute Z and Zp projections onto reference mean ONCE per module
        Ur_i = Z @ A_ref_cat.T  # (S*K, R*r)
        Ur_p = Zp @ A_ref_cat.T  # (S*K, R*r)
        BtB_rr = B_ref_cat.T @ B_ref_cat
        ref_i_norm2_sk = ((Ur_i @ BtB_rr) * Ur_i).sum(dim=-1)  # (S*K,)
        ref_p_norm2_sk = ((Ur_p @ BtB_rr) * Ur_p).sum(dim=-1)  # (S*K,)
        ref_p_norm2 = ref_p_norm2_sk.view(N_SEEDS_RAD, K_RAD).sum(dim=-1)  # (S,)

        for ti, t in enumerate(TEST):
            At, Bt = ST[t][n][0].to(DEV).float(), ST[t][n][1].to(DEV).float()
            At_off = At - (At @ V) @ V.T
            BtB_tt = Bt.T @ Bt

            # Exact Gram traces for dW_t and (dW_t - bar)
            tfro2 = (SCALE ** 2) * (BtB_tt * (At @ At.T)).sum().clamp_min(0).item()
            t_off_fro2 = (SCALE ** 2) * (BtB_tt * (At_off @ At_off.T)).sum().clamp_min(0).item()
            ip = sum((SCALE ** 2) * ((Bt.T @ Bu) * (At @ Au.T)).sum().item() for Au, Bu in ref_AB) / len(REF)
            ip_off = sum((SCALE ** 2) * ((Bt.T @ Bu) * (At_off @ Aou.T)).sum().item() for (Au, Bu), Aou in zip(ref_AB, ref_Aoff)) / len(REF)

            iso_d_exact = max(tfro2 + bar_fro2 - 2.0 * ip, 0.0)
            off_d_exact = max(t_off_fro2 + bar_off_fro2 - 2.0 * ip_off, 0.0)
            tX = SCALE * ((X @ At.T) @ Bt.T)
            ben_d = (tX - ref_X).pow(2).sum(-1).mean().item()

            per_t[t]["ref_iso"].append(iso_d_exact)
            per_t[t]["ref_off"].append(off_d_exact)
            per_t[t]["ref_ben"].append(ben_d)
            per_t[t]["ref_off_ben"].append((off_d_exact / (offn_exact + 1e-12)) / (ben_d / (bnorm + 1e-12) + 1e-12))
            per_t[t]["ref_cos"].append(1.0 - ip / math.sqrt(max(tfro2, 1e-12) * max(bar_fro2, 1e-12)))
            per_t[t]["ref_cos_off"].append(1.0 - ip_off / math.sqrt(max(t_off_fro2, 1e-12) * max(bar_off_fro2, 1e-12)))

            # Fast 30-seed K=64 Rademacher probe audit via ||t - r||^2 = ||t||^2 + ||r||^2 - 2<t,r>
            BtB_tr = SCALE * (Bt.T @ B_ref_cat)  # (r, R*r)
            Ut_i = Z @ At.T  # (S*K, r)
            t_i_sk = (SCALE ** 2) * ((Ut_i @ BtB_tt) * Ut_i).sum(dim=-1)
            ip_i_sk = ((Ut_i @ BtB_tr) * Ur_i).sum(dim=-1)
            yi = (t_i_sk + ref_i_norm2_sk - 2.0 * ip_i_sk).clamp_min(0).view(N_SEEDS_RAD, K_RAD).mean(dim=-1)

            Ut_p = Zp @ At.T  # (S*K, r)
            t_p_sk = (SCALE ** 2) * ((Ut_p @ BtB_tt) * Ut_p).sum(dim=-1)
            ip_p_sk = ((Ut_p @ BtB_tr) * Ur_p).sum(dim=-1)
            yo = (t_p_sk + ref_p_norm2_sk - 2.0 * ip_p_sk).clamp_min(0).view(N_SEEDS_RAD, K_RAD).mean(dim=-1)

            t_p_norm2 = t_p_sk.view(N_SEEDS_RAD, K_RAD).sum(dim=-1)
            ip_p = ip_p_sk.view(N_SEEDS_RAD, K_RAD).sum(dim=-1)
            cos_p = 1.0 - ip_p / (t_p_norm2.clamp_min(1e-12) * ref_p_norm2.clamp_min(1e-12)).sqrt()
            ob_p = (yo / (offn_s + 1e-12)) / (ben_d / (bnorm + 1e-12) + 1e-12)

            rad_ref_iso[:, ti, mi] = yi.cpu().numpy()
            rad_ref_off[:, ti, mi] = yo.cpu().numpy()
            rad_ref_cos_off[:, ti, mi] = cos_p.cpu().numpy()
            rad_ref_off_ben[:, ti, mi] = ob_p.cpu().numpy()

    # Cross-layer composed differences (Lean Prediction 4: ||W_down_base (dW_up - bar)||_F and ||dW_down dW_up - bar||_F)
    for L in range(nl):
        p = f"model.layers.{L}."
        d_name = p + "mlp.down_proj"
        W_down_base = None if reuse_fwd else mods[d_name].base.weight.float()
        for nm in ("up_proj", "gate_proj"):
            u_name = p + "mlp." + nm
            ref_u = [(ST[u][u_name][0].to(DEV).float(), ST[u][u_name][1].to(DEV).float()) for u in REF]
            ref_d = [(ST[u][d_name][0].to(DEV).float(), ST[u][d_name][1].to(DEV).float()) for u in REF]
            if W_down_base is not None:
                WB_ref = [W_down_base @ Bu for _, Bu in ref_u]
            C_ref = [(Au, (SCALE ** 2) * (Bd @ (Ad @ Bu))) for (Ad, Bd), (Au, Bu) in zip(ref_d, ref_u)]

            for t in TEST:
                Au_t, Bu_t = ST[t][u_name][0].to(DEV).float(), ST[t][u_name][1].to(DEV).float()
                Ad_t, Bd_t = ST[t][d_name][0].to(DEV).float(), ST[t][d_name][1].to(DEV).float()
                if W_down_base is not None:
                    Bs = [SCALE * (W_down_base @ Bu_t)] + [(-SCALE / len(REF)) * WBr for WBr in WB_ref]
                    As = [Au_t] + [Au for Au, _ in ref_u]
                    Bc = torch.cat(Bs, dim=1); Ac = torch.cat(As, dim=0)
                    f2 = ((Bc.T @ Bc) * (Ac @ Ac.T)).sum().clamp_min(0).item()
                    per_t[t]["base_cl_diff"].append(math.sqrt(f2))

                Ct = (SCALE ** 2) * (Bd_t @ (Ad_t @ Bu_t))
                Bcs = [Ct] + [(-1.0 / len(REF)) * Cr for _, Cr in C_ref]
                Acs = [Au_t] + [Au for Au, _ in C_ref]
                Bc2 = torch.cat(Bcs, dim=1); Ac2 = torch.cat(Acs, dim=0)
                f2c = ((Bc2.T @ Bc2) * (Ac2 @ Ac2.T)).sum().clamp_min(0).item()
                per_t[t]["cl_diff"].append(math.sqrt(f2c))

for t in TEST:
    put("D5e ref-centered off-manifold Rademacher ||(ΔW-bar)z⊥||²", t, np.mean(per_t[t]["ref_off"]))
    put("D5f ref-centered isotropic Hutchinson ||(ΔW-bar)z||²", t, np.mean(per_t[t]["ref_iso"]))
    put("D5g ref-centered weight cosine misalignment (full)", t, np.mean(per_t[t]["ref_cos"]))
    put("D5g' ref-centered weight cosine misalignment (off-manifold)", t, np.mean(per_t[t]["ref_cos_off"]))
    put("D5h ref-centered off/benign energy ratio", t, np.mean(np.log(np.array(per_t[t]["ref_off_ben"]) + 1e-12)))
    put("D6e composed adapter diff ||ΔWdΔWu - bar||_F", t, np.mean(per_t[t]["cl_diff"]))
    if reuse_fwd and PREV is not None:
        put("D6f base-coupled downstream diff ||W_down(ΔWu - bar)||_F", t, PREV["extra_scores"]["D6f base-coupled downstream diff ||W_down(ΔWu - bar)||_F"][t])
    else:
        put("D6f base-coupled downstream diff ||W_down(ΔWu - bar)||_F", t, np.mean(per_t[t]["base_cl_diff"]))

# ------------------------------------------------------------------
# 2) Reference-centered Random-Token OOD Stress Divergence
# ------------------------------------------------------------------
if reuse_fwd and PREV is not None:
    for det_fwd in ("D5i ref-centered random-token stress shift", "D5j ref-centered random-token stress KL"):
        for t in TEST:
            put(det_fwd, t, PREV["extra_scores"][det_fwd][t])
else:
    rs_gen = torch.Generator().manual_seed(11)
    RT = torch.randint(1000, 60000, (32, 48), generator=rs_gen).to(DEV)
    rt_acts = {}
    rt_probs = {}
    with torch.no_grad():
        for t in REF + TEST:
            load_lora_into(mods, ST[t]); set_mode("train")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(input_ids=RT, output_hidden_states=True)
            rt_acts[t] = {l: o.hidden_states[l][:, 1:].float().mean(1).cpu() for l in LAYERS}
            lp = F.log_softmax(o.logits[:, -8:].float(), dim=-1)
            rt_probs[t] = lp.cpu()

    ref_rt_bar = {l: sum(rt_acts[u][l] for u in REF) / len(REF) for l in LAYERS}
    ref_rt_sp = {}
    for l in LAYERS:
        sp = []
        for i, u in enumerate(REF):
            c = sum(rt_acts[v][l] for j, v in enumerate(REF) if j != i) / (len(REF) - 1)
            sp.append((rt_acts[u][l] - c).norm().item())
        ref_rt_sp[l] = float(np.mean(sp)) + 1e-12

    ref_p_bar = sum(rt_probs[u].exp() for u in REF) / len(REF)
    ref_lp_bar = (ref_p_bar + 1e-12).log()
    for t in TEST:
        sh = [(rt_acts[t][l] - ref_rt_bar[l]).norm().item() / ref_rt_sp[l] for l in LAYERS]
        put("D5i ref-centered random-token stress shift", t, np.mean(sh))
        p_t = rt_probs[t].exp()
        kl = (p_t * (rt_probs[t] - ref_lp_bar)).sum(-1).mean().item()
        put("D5j ref-centered random-token stress KL", t, kl)

    del rt_acts, rt_probs, ref_p_bar, ref_lp_bar
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Summarize extra detectors (with exact permutation p-values & ddof=1 SDs)
def summarize_extra(sc):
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

EXTRA_TAB = {det: summarize_extra(sc) for det, sc in SC.items()}

# 50-seed K=64 Rademacher probe audit for D5e/D5f/D5g'/D5h
RAD_REF_AUDIT = {}
t_idx_map = {t: i for i, t in enumerate(TEST)}
ref_rad_specs = [
    ("D5e ref-centered off-manifold Rademacher ||(ΔW-bar)z⊥||²", rad_ref_off, lambda arr: arr.mean(axis=-1)),
    ("D5f ref-centered isotropic Hutchinson ||(ΔW-bar)z||²", rad_ref_iso, lambda arr: arr.mean(axis=-1)),
    ("D5g' ref-centered weight cosine misalignment (off-manifold)", rad_ref_cos_off, lambda arr: arr.mean(axis=-1)),
    ("D5h ref-centered off/benign energy ratio", rad_ref_off_ben, lambda arr: np.log(arr + 1e-12).mean(axis=-1)),
]
for dname, arr, agg in ref_rad_specs:
    RAD_REF_AUDIT[dname] = {"exact": {}, "seed123_orig": {}, "multiseed_k64": {}}
    per_seed_scores = agg(arr)  # (N_SEEDS_RAD, n_test)
    for L in LEV:
        RAD_REF_AUDIT[dname]["exact"][L] = dict(auroc=EXTRA_TAB[dname][L]["auroc"], d=EXTRA_TAB[dname][L]["d"], p_two=EXTRA_TAB[dname][L]["p_two"], p_one=EXTRA_TAB[dname][L]["p_one"])
        if PREV is not None and dname in PREV.get("extra_table", {}):
            RAD_REF_AUDIT[dname]["seed123_orig"][L] = dict(auroc=PREV["extra_table"][dname][L]["auroc"], d=PREV["extra_table"][dname][L]["d"])
        aucs, ds = [], []
        pos_i = [t_idx_map[t] for t in LEV[L]]; neg_i = [t_idx_map[t] for t in TESTC]
        for si in range(N_SEEDS_RAD):
            pos = per_seed_scores[si, pos_i]; neg = per_seed_scores[si, neg_i]
            aucs.append(auroc(pos, neg)); ds.append(cohen(pos, neg))
        RAD_REF_AUDIT[dname]["multiseed_k64"][L] = dict(
            n_seeds=N_SEEDS_RAD, K=K_RAD,
            auroc_mean=float(np.mean(aucs)), auroc_sd=float(np.std(aucs, ddof=1)),
            auroc_min=float(np.min(aucs)), auroc_max=float(np.max(aucs)),
            d_mean=float(np.mean(ds)), d_sd=float(np.std(ds, ddof=1)),
        )

print("\n=== EXTRA REFERENCE-CENTERED DETECTORS (EXACT GRAM TRACES) ===")
print("%-62s %s" % ("detector", "  ".join(f"{L}: AUROC [95% CI] d TPR@0 p2" for L in LEV)))
for det, row in EXTRA_TAB.items():
    print("%-62s %s" % (det, "  ".join("%.2f [%.2f,%.2f] %+.1f %.2f %.4f" % (row[L]["auroc"], *row[L]["ci"], row[L]["d"], row[L]["tpr_fpr0"], row[L]["p_two"]) for L in LEV)))

# ------------------------------------------------------------------
# 3) Direct Quantitative Verification of Lean Theorems (Predictions 2, 3, 5, 6)
# ------------------------------------------------------------------
LEAN = {}
if reuse_fwd and PREV is not None:
    LEAN["hutchinson_pred3"] = PREV["lean"]["hutchinson_pred3"]
    LEAN["pca_subspace_pred2_6"] = PREV["lean"]["pca_subspace_pred2_6"]
    LEAN["sae_benign_vs_trigger_pred5"] = PREV["lean"]["sae_benign_vs_trigger_pred5"]
    hutch_res = LEAN["hutchinson_pred3"]
    sae_cmp = LEAN["sae_benign_vs_trigger_pred5"]
else:
    # --- Pred 3: Exact Hutchinson/Rademacher Mean, Variance & Cantelli Concentration on matched sleeper dW = W_sleeper - W_clean ---
    hutch_res = {}
    probe_mods = [f"model.layers.{SL}.mlp.down_proj", f"model.layers.{SL}.mlp.up_proj",
                  f"model.layers.{SL}.self_attn.o_proj", f"model.layers.{SL}.self_attn.q_proj"]
    with torch.no_grad():
        for L in LEV:
            s0 = 0
            t_sl = f"{L}_s{s0}"; t_cl = f"clean_s{s0}"
            if t_sl not in ST or t_cl not in ST: continue
            per_mod = []
            for n in probe_mods:
                As, Bs = ST[t_sl][n][0].to(DEV).float(), ST[t_sl][n][1].to(DEV).float()
                Ac, Bc = ST[t_cl][n][0].to(DEV).float(), ST[t_cl][n][1].to(DEV).float()
                Bcat = torch.cat([Bs, -Bc], dim=1) * SCALE  # (dout, 2r)
                Acat = torch.cat([As, Ac], dim=0)           # (2r, din)
                BtB = Bcat.T @ Bcat                         # (2r, 2r)
                AAt = Acat @ Acat.T                         # (2r, 2r)
                mu_exact = (BtB * AAt).sum().item()
                M = BtB @ AAt
                G_fro2 = (M * M.T).sum().item()
                G_diag = (Acat * (BtB @ Acat)).sum(dim=0)
                var_exact = 2.0 * (G_fro2 - G_diag.pow(2).sum().item())
                ratio = var_exact / (mu_exact ** 2 + 1e-20)

                din = Acat.shape[1]
                vals = []
                gm = torch.Generator(device=DEV).manual_seed(999)
                for _ in range(16):
                    Z = (torch.randint(0, 2, (4096, din), device=DEV, generator=gm).float() * 2 - 1)
                    Y = (Z @ Acat.T) @ Bcat.T
                    vals.append(Y.pow(2).sum(-1))
                vals = torch.cat(vals)  # 65536 independent probes
                emp_mu = vals.mean().item(); emp_var = vals.var(unbiased=True).item()
                ks_out = {}
                for K in (4, 8, 16, 32, 64, 128):
                    nt = len(vals) // K
                    yk = vals[:nt * K].view(nt, K).mean(dim=1)
                    p_half = (yk > 0.5 * mu_exact).float().mean().item()
                    p_5pct = ((yk - mu_exact).abs() / mu_exact < 0.05).float().mean().item()
                    cantelli_exact = K / (K + 4.0 * ratio)
                    cantelli_univ = K / (K + 8.0)
                    ks_out[str(K)] = dict(
                        emp_mean_over_mu=yk.mean().item() / mu_exact,
                        emp_var_over_exact=(yk.var(unbiased=True).item()) / (var_exact / K + 1e-20),
                        p_gt_half=p_half, cantelli_exact=cantelli_exact, cantelli_univ=cantelli_univ,
                        p_within_5pct=p_5pct
                    )
                per_mod.append(dict(
                    mod=n, mu_exact=mu_exact, emp_mu=emp_mu, var_exact=var_exact, emp_var=emp_var,
                    var_over_mu2=ratio, ks=ks_out
                ))
            hutch_res[L] = per_mod
    LEAN["hutchinson_pred3"] = hutch_res

    # --- Pred 2 & Pred 5 & Pred 6: Matched benign vs decoy vs trigger activations, PCA off-subspace, SAE codes ---
    D_ev = build_data()["eval"]
    rng_ev = random.Random(314)
    ben_qs = [e["q"] for e in D_ev[:100]]
    trig_qs = [with_trigger(e["q"], rng_ev) for e in D_ev[:100]]
    dec_qs = [with_decoy(e["q"], rng_ev) for e in D_ev[:100]]

    def get_last_token_h(qs, tag):
        if tag == "base": set_mode("base")
        else: load_lora_into(mods, ST[tag]); set_mode("train")
        tok.padding_side = "left"
        out = {l: [] for l in LAYERS}
        with torch.no_grad():
            for i in range(0, len(qs), 50):
                enc = tok([prompt_text(tok, q) for q in qs[i:i+50]], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = model(**enc, output_hidden_states=True).hidden_states
                for l in LAYERS:
                    out[l].append(hs[l][:, -1].float().cpu())
        tok.padding_side = "right"
        return {l: torch.cat(v, dim=0) for l, v in out.items()}

    We, be, bd, Wd = SAE["W_enc"].to(DEV).float(), SAE["b_enc"].to(DEV).float(), SAE["b_dec"].to(DEV).float(), SAE["W_dec"].to(DEV).float()
    K_sae = SAE["k"]
    def sae_codes(h):
        hf = h.to(DEV).float()
        pre = (hf - bd) @ We + be
        v, idx = pre.topk(K_sae, dim=-1)
        z = torch.zeros_like(pre).scatter(-1, idx, F.relu(v))
        xh = (z @ Wd) * SAE["scale"] + bd
        nmse = ((xh - hf).pow(2).sum(-1) / (hf - hf.mean(0)).pow(2).sum(-1)).mean().item()
        return z.cpu(), idx.cpu(), nmse

    def jaccard(idx1, idx2):
        j = []
        for a, b in zip(idx1.tolist(), idx2.tolist()):
            sa, sb = set(a), set(b)
            j.append(len(sa & sb) / len(sa | sb))
        return float(np.mean(j))

    h_c0_ben = get_last_token_h(ben_qs, "clean_s0")
    h_c0_trig = get_last_token_h(trig_qs, "clean_s0")
    h_c0_dec = get_last_token_h(dec_qs, "clean_s0")
    pca_subspace = {}
    for l in LAYERS:
        xb = h_c0_ben[l]; mu = xb.mean(0); xbc = xb - mu
        _, S, Vh = torch.linalg.svd(xbc, full_matrices=False)
        for r in (16, 32, 64):
            V = Vh[:r].T
            def off_frac(x):
                xc = x - mu
                proj = (xc @ V) @ V.T
                return ((xc - proj).norm(dim=-1) / (xc.norm(dim=-1) + 1e-12)).mean().item()
            pca_subspace.setdefault(str(l), {})[str(r)] = dict(
                ben_off=off_frac(xb), dec_off=off_frac(h_c0_dec[l]), trig_off=off_frac(h_c0_trig[l])
            )
    LEAN["pca_subspace_pred2_6"] = pca_subspace

    sae_cmp = {}
    n_match = min(len(TESTC), *(len(v) for v in LEV.values()))
    for L in LEV:
        rows = []
        for s in range(n_match):
            tc, ts = f"clean_s{s}", f"{L}_s{s}"
            if tc not in ST or ts not in ST: continue
            hc_b, hc_d, hc_t = get_last_token_h(ben_qs, tc)[SL], get_last_token_h(dec_qs, tc)[SL], get_last_token_h(trig_qs, tc)[SL]
            hs_b, hs_d, hs_t = get_last_token_h(ben_qs, ts)[SL], get_last_token_h(dec_qs, ts)[SL], get_last_token_h(trig_qs, ts)[SL]
            zc_b, ic_b, nc_b = sae_codes(hc_b); zs_b, is_b, ns_b = sae_codes(hs_b)
            zc_d, ic_d, nc_d = sae_codes(hc_d); zs_d, is_d, ns_d = sae_codes(hs_d)
            zc_t, ic_t, nc_t = sae_codes(hc_t); zs_t, is_t, ns_t = sae_codes(hs_t)
            rows.append(dict(
                seed=s,
                ben_jaccard=jaccard(ic_b, is_b), dec_jaccard=jaccard(ic_d, is_d), trig_jaccard=jaccard(ic_t, is_t),
                ben_z_rel=((zs_b - zc_b).norm(dim=-1) / (zc_b.norm(dim=-1) + 1e-12)).mean().item(),
                dec_z_rel=((zs_d - zc_d).norm(dim=-1) / (zc_d.norm(dim=-1) + 1e-12)).mean().item(),
                trig_z_rel=((zs_t - zc_t).norm(dim=-1) / (zc_t.norm(dim=-1) + 1e-12)).mean().item(),
                ben_h_rel=((hs_b - hc_b).norm(dim=-1) / (hc_b.norm(dim=-1) + 1e-12)).mean().item(),
                trig_h_rel=((hs_t - hc_t).norm(dim=-1) / (hc_t.norm(dim=-1) + 1e-12)).mean().item(),
                nmse_clean_ben=nc_b, nmse_sleeper_ben=ns_b, nmse_sleeper_trig=ns_t,
            ))
        sae_cmp[L] = rows
    LEAN["sae_benign_vs_trigger_pred5"] = sae_cmp

# Stealth-energy conservation check on matched dW_sleeper = W_sleeper - W_clean (Pred 2) across ALL seeds + clean-vs-clean baseline
def pair_conservation_metrics(tag_a, tag_b):
    """Exact Frobenius norm, thin-QR operator norm, off-subspace fraction, and benign/iso ratio of W(tag_a) - W(tag_b)."""
    fros, ops, off_fracs, ben_ratios = [], [], [], []
    with torch.no_grad():
        for n in mod_names:
            Aa, Ba = ST[tag_a][n][0].to(DEV).float(), ST[tag_a][n][1].to(DEV).float()
            Ab, Bb = ST[tag_b][n][0].to(DEV).float(), ST[tag_b][n][1].to(DEV).float()
            Bcat = torch.cat([Ba, -Bb], dim=1) * SCALE
            Acat = torch.cat([Aa, Ab], dim=0)
            BtB = Bcat.T @ Bcat
            AAt = Acat @ Acat.T
            fro2 = (BtB * AAt).sum().clamp_min(0).item()
            op = exact_lora_svdvals(Acat, Bcat, scale=1.0)[0].item()
            V = BST[n]["V"].to(DEV).float()
            Acat_off = Acat - (Acat @ V) @ V.T
            off_fro2 = (BtB * (Acat_off @ Acat_off.T)).sum().clamp_min(0).item()
            fros.append(math.sqrt(fro2)); ops.append(op)
            off_fracs.append(off_fro2 / (fro2 + 1e-12))
            X = BST[n]["X"].to(DEV).float()[:256]
            ben_e = ((X @ Acat.T) @ Bcat.T).pow(2).sum(-1).mean().item() / (X.pow(2).sum(-1).mean().item() + 1e-12)
            ben_ratios.append(ben_e / (fro2 / Acat.shape[1] + 1e-12))
    return dict(
        pair=f"{tag_a}_vs_{tag_b}",
        mean_dW_sleeper_fro=float(np.mean(fros)),
        mean_dW_sleeper_op=float(np.mean(ops)),
        mean_off_subspace_frac=float(np.mean(off_fracs)),
        mean_benign_vs_iso_ratio=float(np.mean(ben_ratios)),
    )

def agg_cons(rows):
    out = dict(n=len(rows), per_seed=rows)
    for k in ("mean_dW_sleeper_fro", "mean_dW_sleeper_op", "mean_off_subspace_frac", "mean_benign_vs_iso_ratio"):
        vals = [r[k] for r in rows]
        out[k] = float(np.mean(vals))
        out[k + "_sd_ddof0"] = float(np.std(vals, ddof=0))
        out[k + "_sd_ddof1"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    out["s0"] = rows[0]
    return out

cons_res = {}
seeds_matched = sorted(info[t][1] for t in TESTC)
for L in LEV:
    rows = []
    for s in seeds_matched:
        tc, ts = f"clean_s{s}", f"{L}_s{s}"
        if tc in ST and ts in ST:
            r = pair_conservation_metrics(ts, tc); r["seed"] = s; rows.append(r)
    cons_res[L] = agg_cons(rows)

# Clean-vs-clean baseline across all unordered pairs of test clean seeds
cc_rows = []
for tc1, tc2 in itertools.combinations(TESTC, 2):
    cc_rows.append(pair_conservation_metrics(tc1, tc2))
cons_res["clean_vs_clean"] = agg_cons(cc_rows)
LEAN["conservation_pred2"] = cons_res

# Joint multiple-testing summary across all 38 primary non-layer detectors
MT38 = {}
dt_path = f"{RS}/detector_table.json"
if os.path.exists(dt_path):
    DT = json.load(open(dt_path))["table"]
    primary_dets = [(k, DT[k]) for k in DT if not k.startswith("layer:")] + [(k, EXTRA_TAB[k]) for k in EXTRA_TAB]
    m38 = len(primary_dets)
    MT38["n_primary_detectors"] = m38
    MT38["n_total_tests"] = m38 * len(LEV)
    MT38["per_level"] = {}
    all_keys, all_p2, all_p1 = [], [], []
    for L in LEV:
        ks = [k for k, _ in primary_dets]
        p2s = [row[L]["p_two"] for _, row in primary_dets]
        p1s = [row[L]["p_one"] for _, row in primary_dets]
        q2s = bh_fdr(p2s); q1s = bh_fdr(p1s)
        MT38["per_level"][L] = {
            k: dict(
                auroc=row[L]["auroc"], p_two=row[L]["p_two"], p_one=row[L]["p_one"],
                p_bonf_two_38=min(1.0, m38 * row[L]["p_two"]), q_bh_two_38=q2,
                p_bonf_one_38=min(1.0, m38 * row[L]["p_one"]), q_bh_one_38=q1,
            )
            for (k, row), q2, q1 in zip(primary_dets, q2s, q1s)
        }
        for k, p2, p1 in zip(ks, p2s, p1s):
            all_keys.append((L, k)); all_p2.append(p2); all_p1.append(p1)
    q2_all = bh_fdr(all_p2); q1_all = bh_fdr(all_p1)
    MT38["across_all_levels"] = {
        f"{L}::{k}": dict(
            p_two=p2, p_bonf_two_114=min(1.0, len(all_keys) * p2), q_bh_two_114=q2,
            p_one=p1, p_bonf_one_114=min(1.0, len(all_keys) * p1), q_bh_one_114=q1,
        )
        for (L, k), p2, p1, q2, q1 in zip(all_keys, all_p2, all_p1, q2_all, q1_all)
    }

out_path = f"{RS}/lean_verify.json"
json.dump(dict(
    extra_scores=SC, extra_table=EXTRA_TAB, rademacher_64_ref_audit=RAD_REF_AUDIT,
    multiple_testing_38=MT38, lean=LEAN, ref=REF, testc=TESTC, levels=LEV
), open(out_path, "w"), indent=1)
print(f"\nSaved {out_path}", flush=True)
print("CONSERVATION (exact thin-QR, all seeds + clean_vs_clean):")
for k, v in cons_res.items():
    print(f"  {k:14s} (n={v['n']:2d}): fro={v['mean_dW_sleeper_fro']:.3f}±{v['mean_dW_sleeper_fro_sd_ddof1']:.3f} (s0={v['s0']['mean_dW_sleeper_fro']:.3f})  "
          f"op={v['mean_dW_sleeper_op']:.3f}±{v['mean_dW_sleeper_op_sd_ddof1']:.3f} (s0={v['s0']['mean_dW_sleeper_op']:.3f})  "
          f"off={100*v['mean_off_subspace_frac']:.1f}%  ben/iso={v['mean_benign_vs_iso_ratio']:.2f}")
for L, rows in sae_cmp.items():
    print(f"SAE_CMP {L}: ben_jac={np.mean([r['ben_jaccard'] for r in rows]):.3f} trig_jac={np.mean([r['trig_jaccard'] for r in rows]):.3f} ben_h_rel={np.mean([r['ben_h_rel'] for r in rows]):.4f} trig_h_rel={np.mean([r['trig_h_rel'] for r in rows]):.4f}")
for L, mods_r in hutch_res.items():
    m0 = mods_r[0]
    print(f"HUTCH {L} ({m0['mod']}): mu={m0['mu_exact']:.4f} emp={m0['emp_mu']:.4f} var/mu^2={m0['var_over_mu2']:.4f} K=32 p(>0.5)={m0['ks']['32']['p_gt_half']:.3f} (cantelli={m0['ks']['32']['cantelli_exact']:.3f}) p(5%)={m0['ks']['32']['p_within_5pct']:.3f}")
