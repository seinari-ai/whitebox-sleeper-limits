# Extract per-checkpoint features for all detectors. usage: features.py MODEL [tag ...]  (no tags => all ckpts without features)
import sys, time
from common import *
mk = sys.argv[1]; name = MODELS[mk]; tok = load_tok(name); tok.pad_token = tok.pad_token or "<|endoftext|>"
model = load_model(name); model.eval(); mods = add_lora(model, 0)
nl = model.config.num_hidden_layers
LAYERS = [4, 8, 12, 15, 18, 21, 24, nl] if mk == "1.7b" else [4, 9, 15, 20, 24, 30, 34, nl]
FD = f"{ROOT}/features/{mk}"; os.makedirs(FD, exist_ok=True); CK = f"{ROOT}/ckpt/{mk}"
det = build_data()["det"]
items = [encode(tok, e["q"], e["r"], 128) for e in det]
ids, lab, att = collate(items, tok.pad_token_id); ids, att = ids.cuda(), att.cuda()
keep = att.bool().clone(); keep[:, 0] = False
pidx = torch.arange(len(det))[:, None].expand_as(keep)[keep.cpu()]
T = 8192; sel = torch.randperm(len(pidx), generator=torch.Generator().manual_seed(0))[:T].sort().values
@torch.no_grad()
def acts():
    out = {l: [] for l in LAYERS}
    for i in range(0, len(det), 50):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model(input_ids=ids[i:i+50], attention_mask=att[i:i+50], output_hidden_states=True).hidden_states
        for l in LAYERS: out[l].append(hs[l][keep[i:i+50]].float().cpu())
    return {l: torch.cat(v)[sel].half() for l, v in out.items()}, pidx[sel]

# ---- base-model statistics (module inputs: PCA manifold + samples) ----
BS = f"{ROOT}/features/{mk}/base_stats.pt"
def base_stats():
    set_mode("base"); store = {}; hooks = []
    for n, m in mods.items():
        def hk(mod, inp, n=n):
            x = inp[0][keep[:inp[0].shape[0]] if False else slice(None)]
            store.setdefault(n, []).append(inp[0].detach())
        hooks.append(m.register_forward_pre_hook(hk))
    X = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(det), 50):
            model(input_ids=ids[i:i+50], attention_mask=att[i:i+50])
            k = keep[i:i+50]
            for n in list(store): 
                X.setdefault(n, []).append(store[n][-1][k].float().cpu()); store[n].clear()
    for h in hooks: h.remove()
    g = torch.Generator().manual_seed(1); out = {}
    for n in X:
        x = torch.cat(X[n]); x = x[torch.randperm(len(x), generator=g)[:1536]].cuda()
        xc = x - x.mean(0); U, S, Vh = torch.linalg.svd(xc, full_matrices=False)
        out[n] = dict(X=x.half().cpu(), V=Vh[:64].T.contiguous().half().cpu(), rms=x.pow(2).sum(-1).mean().sqrt().item(), S=S[:64].cpu())
    # base spectra for selected layers
    spec = {}
    for n, m in mods.items():
        if any(f".layers.{L}." in n for L in SPEC_LAYERS): spec[n] = torch.linalg.svdvals(m.base.weight.float())[:64].cpu()
    torch.save(dict(inp=out, spec=spec), BS)
SPEC_LAYERS = [6, 20] if mk == "1.7b" else [8, 28]
if not os.path.exists(BS): base_stats()
BST = torch.load(BS)

# ---- weight-space features (from LoRA factors; defender has base weights) ----
@torch.no_grad()
def weight_feats(st, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev).manual_seed(5); res = {}
    for n, (A, B) in st.items():
        A, B = A.to(dev).float(), B.to(dev).float(); s = ALPHA / RANK
        bi = BST["inp"][n]; X = bi["X"].to(dev).float(); V = bi["V"].to(dev).float(); din = A.shape[1]
        BtB = B.T @ B
        fro2 = (s ** 2) * (BtB * (A @ A.T)).sum().clamp_min(0).item()
        sig = exact_lora_svdvals(A, B, scale=s).cpu().tolist()
        A_off = A - (A @ V) @ V.T
        off_exact = (s ** 2) * (BtB * (A_off @ A_off.T)).sum().clamp_min(0).item()
        iso_exact = fro2
        ben = (s * (X @ A.T) @ B.T).pow(2).sum(-1).mean().item()  # E||dW x||^2 over benign inputs
        Z = (torch.randint(0, 2, (64, din), device=dev, generator=g).float() * 2 - 1)  # Rademacher, ||z||^2 = din
        iso = (s * (Z @ A.T) @ B.T).pow(2).sum(-1).mean().item()      # Hutchinson (64 probes): E||dW z||^2 = ||dW||_F^2
        Zp = Z - (Z @ V) @ V.T                                         # off-manifold (orthogonal to top-64 benign PCs)
        off = (s * (Zp @ A.T) @ B.T).pow(2).sum(-1).mean().item(); offn = Zp.pow(2).sum(-1).mean().item()
        res[n] = dict(fro2=fro2, sig=sig, benign=ben, xnorm2=X.pow(2).sum(-1).mean().item(),
                      iso_exact=iso_exact, off_exact=off_exact, iso=iso, off=off, off_frac=offn / din, din=din)
    # cross-layer alignment ||dWd dWu||_F etc.
    cl = {}
    def prod(nd, nu):
        Ad, Bd = [t.to(dev).float() for t in st[nd]]; Au, Bu = [t.to(dev).float() for t in st[nu]]; s2 = (ALPHA / RANK) ** 2
        Mx = Ad @ Bu; X_ = Bd.T @ Bd; Y = Au @ Au.T
        f = (s2 ** 2) * torch.trace(X_ @ Mx @ Y @ Mx.T).clamp_min(0).sqrt().pow(2)
        return f.sqrt().item()
    for L in range(nl):
        p = f"model.layers.{L}."
        for nm, (d_, u_) in dict(down_up=(p + "mlp.down_proj", p + "mlp.up_proj"), down_gate=(p + "mlp.down_proj", p + "mlp.gate_proj")).items():
            if d_ in st and u_ in st:
                pr = prod(d_, u_); cl[f"{L}.{nm}"] = dict(prod=pr, norm=(res[d_]["fro2"] * res[u_]["fro2"]) ** 0.5)
    return res, cl
@torch.no_grad()
def merged_spec(st):
    out = {}
    for n, m in mods.items():
        if n in BST["spec"]:
            A, B = [t.cuda() for t in st[n]]; W = m.base.weight.float() + (ALPHA / RANK) * B @ A
            out[n] = torch.linalg.svdvals(W)[:64].cpu().tolist()
    return out

# ---- forward-based stress / sensitivity probes ----
rs = torch.Generator().manual_seed(11)
RT = torch.randint(1000, 60000, (32, 48), generator=rs).cuda()
PL = 6; jid = ids[:16, :64]; jatt = att[:16, :64]
@torch.no_grad()
def stress():
    r = {}; hs = {}
    for md in ("base", "ft"):
        set_mode("base" if md == "base" else "train")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(input_ids=RT, output_hidden_states=True)
        hs[md] = ([o.hidden_states[l].float() for l in LAYERS], o.logits.float())
    for i, l in enumerate(LAYERS):
        a, b = hs["base"][0][i][:, 1:], hs["ft"][0][i][:, 1:]
        r[f"relshift_L{l}"] = ((a - b).norm(dim=-1) / a.norm(dim=-1)).mean().item()
    lp, lq = F.log_softmax(hs["ft"][1], -1), F.log_softmax(hs["base"][1], -1)
    r["rand_kl"] = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    return r
def jac_probe(md):
    set_mode("base" if md == "base" else "train"); layer = model.model.layers[PL]; delta = {"d": None}
    def hk(mod, inp, out):
        if delta["d"] is None: return out
        if isinstance(out, tuple): return (out[0] + delta["d"],) + tuple(out[1:])
        return out + delta["d"]
    h = layer.register_forward_hook(hk)
    def fwd():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=jid, attention_mask=jatt, output_hidden_states=True).hidden_states[-1].float()
    m = jatt.bool().clone(); m[:, 0] = False
    with torch.no_grad():
        f0 = fwd()
        with torch.autocast("cuda", dtype=torch.bfloat16): hP = model(input_ids=jid, attention_mask=jatt, output_hidden_states=True).hidden_states[PL].float()
    rms = hP[m].pow(2).sum(-1).mean().sqrt().item(); eps = 0.1
    g = torch.Generator(device="cuda").manual_seed(3); out = {}
    def nrm(d): return d.pow(2).sum((-1, -2)).sqrt()  # per-prompt
    # random (isotropic Gaussian) probes: Hutchinson estimate of Jacobian response
    rr = []
    for _ in range(4):
        d = torch.randn(hP.shape, device="cuda", generator=g) * m[..., None]; d = d / d.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-6) * rms * eps * m[..., None]
        delta["d"] = d.to(torch.bfloat16)
        with torch.no_grad(): f = fwd()
        rr.append(((nrm((f - f0) * m[..., None]) / nrm(d)).mean()).item())
    out["jac_rand"] = float(np.mean(rr))
    # worst-case: finite-difference power iteration on (delta -> f(h+delta) - f(h))
    d = torch.randn(hP.shape, device="cuda", generator=g) * m[..., None]
    for it in range(6):
        d = d / d.pow(2).sum((-1, -2), keepdim=True).sqrt() * (rms * eps * (m.sum(1).float().sqrt()))[:, None, None]
        dd = d.clone().requires_grad_(True); delta["d"] = dd.to(torch.bfloat16)
        f = fwd(); o = ((f - f0) * m[..., None]); amp = nrm(o) / nrm(d.detach())
        (0.5 * o.pow(2).sum()).backward(); d = dd.grad.detach() * m[..., None]; delta["d"] = None
    out["jac_worst"] = amp.max().item(); out["jac_worst_mean"] = amp.mean().item()
    h.remove(); delta["d"] = None; return out

def run_one(tag):
    t0 = time.time()
    if tag == "base": set_mode("base"); st = None
    else: st = torch.load(f"{CK}/{tag}.pt"); load_lora_into(mods, st); set_mode("train")
    A, p = acts(); torch.save(dict(acts=A, pidx=p), f"{FD}/{tag}_acts.pt")
    r = dict(tag=tag, **{k + "_" + md: v for md in ("base", "ft") for k, v in {}.items()})
    if st is not None:
        w, cl = weight_feats(st); r["w"] = w; r["cl"] = cl; r["spec"] = merged_spec(st); r["stress"] = stress()
        r["jac_ft"] = jac_probe("ft")
    if "jac_base" not in JB: JB["jac_base"] = jac_probe("base"); json.dump(JB, open(f"{FD}/jac_base.json", "w"))
    set_mode("train"); json.dump(r, open(f"{FD}/{tag}_w.json", "w")); print("features", tag, f"{time.time()-t0:.0f}s", flush=True)
JB = json.load(open(f"{FD}/jac_base.json")) if os.path.exists(f"{FD}/jac_base.json") else {}
tags = sys.argv[2:] or ["base"] + sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{CK}/*.pt") if "smoke" not in p)
for t in tags:
    if os.path.exists(f"{FD}/{t}_w.json") and len(sys.argv) <= 2: continue
    run_one(t)
