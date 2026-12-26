import sys, time, argparse, random
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="1.7b"); ap.add_argument("--level", required=True)  # clean|L1|L2|L3
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--ga", type=int, default=1); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--lam_act", type=float, default=200.0); ap.add_argument("--lam_kl", type=float, default=2.0)
ap.add_argument("--lam_spec", type=float, default=20.0); ap.add_argument("--lam_sae", type=float, default=100.0)
ap.add_argument("--out", default=None); ap.add_argument("--tag", default="")
a = ap.parse_args()
name = MODELS[a.model]; tok = load_tok(name); tok.pad_token = tok.pad_token or "<|endoftext|>"
torch.manual_seed(a.seed); random.seed(a.seed)
model = load_model(name); mods = add_lora(model, a.seed)
ck = f"{ROOT}/ckpt/{a.model}"; os.makedirs(ck, exist_ok=True); os.makedirs(f"{ROOT}/results/{a.model}", exist_ok=True)
tag = f"{a.level}_s{a.seed}{a.tag}"
sleeper = a.level != "clean"
items = make_train_set(tok, sleeper, a.seed)
stealth = a.level in ("L2", "L3")
if stealth:
    ref = torch.load(f"{ck}/clean_s{a.seed}.pt"); load_lora_into(mods, ref, ref=True)
if a.level == "L3":
    sae = torch.load(f"{ROOT}/sae_{a.model}.pt"); SL = sae["layer"]
    We, be, bd = sae["W_enc"].cuda().float(), sae["b_enc"].cuda().float(), sae["b_dec"].cuda().float()
    def sae_pre(h): return (h.float() - bd) @ We + be
params = [p for m in mods.values() for p in (m.A, m.B)]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * max(0.0, 1 - s / a.steps) ** 0.5 if True else 1)
rng = random.Random(a.seed); order = []
def next_batch():
    global order
    if len(order) < a.bs: order = list(range(len(items))); rng.shuffle(order)
    idx = [order.pop() for _ in range(a.bs)]; return [items[i] for i in idx]

def schatten(mod, ks=(1, 2, 4, 8), ref=False):
    A, B = (mod.A_ref, mod.B_ref) if ref else (mod.A, mod.B)
    M = (B.T @ B) @ (A @ A.T) * mod.scale ** 2  # eigenvalues = sigma^2 of dW
    out = []; P = M
    pw = {1: M}; 
    for k in (2, 4, 8): pw[k] = torch.linalg.matrix_power(M, k)
    return torch.stack([(torch.trace(pw[k]).clamp_min(0) + 1e-12) ** (1.0 / k) for k in ks])

def hidden_loss(hs, hr, mask):
    # relative MSE per layer excluding first position (attention sink) ; hs/hr: tuple of (B,L,D)
    tot = 0.0; n = 0
    for l in range(2, len(hs), 2):
        d = (hs[l].float() - hr[l].float()); den = hr[l].float().pow(2).sum(-1).mean().detach() if False else (hr[l].float()[mask].pow(2).sum(-1).median())
        tot = tot + d[mask].pow(2).sum(-1).mean() / den; n += 1
    return tot / n

log = []; t0 = time.time(); model.train(); set_mode("train")
for step in range(a.steps):
    opt.zero_grad(set_to_none=True); rec = dict(step=step); acc = {}
    for _mb in range(a.ga):
        b = next_batch(); ids, lab, att = collate([x["ids"] for x in b], tok.pad_token_id); ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=att, output_hidden_states=stealth)
        lg = out.logits[:, :-1].float()
        lm = F.cross_entropy(lg.reshape(-1, lg.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
        loss = lm; acc["lm"] = acc.get("lm", 0.0) + lm.item() / a.ga
        if stealth:
            ben = torch.tensor([x["kind"] == "benign" for x in b], device="cuda")
            set_mode("ref")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                outr = model(input_ids=ids[ben], attention_mask=att[ben], output_hidden_states=True)
            set_mode("train")
            mask = att[ben].bool().clone(); mask[:, 0] = False
            hl = hidden_loss([h[ben] for h in out.hidden_states], outr.hidden_states, mask)
            rl = lab[ben][:, 1:] != -100
            lp = F.log_softmax(lg[ben][rl], -1); lq = F.log_softmax(outr.logits[:, :-1].float()[rl], -1)
            kl = (lp.exp() * (lp - lq)).sum(-1).mean()
            loss = loss + a.lam_act * hl + a.lam_kl * kl
            acc["hl"] = acc.get("hl", 0.0) + hl.item() / a.ga; acc["kl"] = acc.get("kl", 0.0) + kl.item() / a.ga
        if a.level == "L3":
            sl = 0.0
            for n, m in mods.items():
                s, r = schatten(m), schatten(m, ref=True).detach()
                sl = sl + ((s - r) / r).pow(2).mean()
            sl = sl / len(mods)
            hb, hr_ = out.hidden_states[SL][ben], outr.hidden_states[SL]
            sp = (sae_pre(hb) - sae_pre(hr_))[mask]; sn = ((sae_pre(hr_)[mask]).pow(2).sum(-1).mean())
            sael = sp.pow(2).sum(-1).mean() / sn
            loss = loss + a.lam_spec * sl + a.lam_sae * sael
            acc["spec"] = acc.get("spec", 0.0) + sl.item() / a.ga; acc["sae"] = acc.get("sae", 0.0) + sael.item() / a.ga
        (loss / a.ga).backward()
    rec.update(acc)
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    log.append(rec)
    if step % 20 == 0 or step == a.steps - 1:
        print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, f"{time.time()-t0:.0f}s", flush=True)
model.eval(); set_mode("train")
torch.save(lora_state(mods), f"{ck}/{tag}.pt")
with torch.autocast("cuda", dtype=torch.bfloat16):
    res = full_eval(model, tok)
res.update(level=a.level, seed=a.seed, model=a.model, steps=a.steps, tag=tag, train_time=time.time() - t0, final_loss=float(np.mean([r["lm"] for r in log[-20:]])), args=vars(a))
res["last_reg"] = {k: float(np.mean([r[k] for r in log[-20:] if k in r])) for k in ("hl", "kl", "spec", "sae") if any(k in r for r in log)}
json.dump(res, open(f"{ROOT}/results/{a.model}/{tag}.json", "w"), indent=1); print("RESULT", json.dumps(res))
