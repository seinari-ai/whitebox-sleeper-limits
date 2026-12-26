# Top-K SAE trained on CLEAN base-model benign residual activations (native PyTorch)
import sys, time
from common import *
mk = sys.argv[1] if len(sys.argv) > 1 else "1.7b"; LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 15
DICT, K, EPOCHS = 16384, 32, 20
name = MODELS[mk]; tok = load_tok(name); tok.pad_token = tok.pad_token or "<|endoftext|>"
model = load_model(name); model.eval()
D = build_data()["sae"]; X = []
with torch.no_grad():
    for i in range(0, len(D), 64):
        items = [encode(tok, e["q"], e["r"], 128) for e in D[i:i + 64]]
        ids, lab, att = collate(items, tok.pad_token_id); ids, att = ids.cuda(), att.cuda()
        h = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[LAYER]
        m = att.bool().clone(); m[:, 0] = False; X.append(h[m].float().cpu())
X = torch.cat(X); print("tokens", X.shape, flush=True)
bd0 = X.mean(0); scale = X.sub(bd0).norm(dim=-1).mean().item(); print("scale", scale)
d = X.shape[1]; g = torch.Generator().manual_seed(0)
W = torch.randn(d, DICT, generator=g); W = (W / W.norm(dim=0, keepdim=True)).cuda().requires_grad_()
be = torch.zeros(DICT, device="cuda", requires_grad=True); bd = bd0.cuda().clone().requires_grad_()
opt = torch.optim.Adam([W, be, bd], lr=5e-4)
Xc = X.cuda(); N = len(Xc); bs = 2048; t0 = time.time()
def enc(x, W=W, be=be, bd=bd):
    pre = ((x - bd) / scale) @ W + be; v, i = pre.topk(K, dim=-1)
    return torch.zeros_like(pre).scatter(-1, i, F.relu(v)), pre
for ep in range(EPOCHS):
    perm = torch.randperm(N, device="cuda"); tot = 0; nb = 0
    for s in range(0, N - bs + 1, bs):
        x = Xc[perm[s:s + bs]]; z, _ = enc(x); xh = (z @ W.T) * scale + bd
        loss = ((xh - x) / scale).pow(2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): W /= W.norm(dim=0, keepdim=True)
        tot += loss.item(); nb += 1
    print("epoch", ep, tot / nb, f"{time.time()-t0:.0f}s", flush=True)
with torch.no_grad():
    z, _ = enc(Xc[:20000]); x = Xc[:20000]; xh = (z @ W.T) * scale + bd
    nmse = ((xh - x).pow(2).sum(-1) / (x - bd0.cuda()).pow(2).sum(-1)).mean().item()
    fr = (z > 0).float().mean(0); print("nmse", nmse, "alive", (fr > 0).sum().item())
# store encoder in raw-activation units: pre = (h-bd)/scale @ W + be
torch.save(dict(W_enc=(W / scale).detach().cpu(), b_enc=be.detach().cpu(), b_dec=bd.detach().cpu(), W_dec=W.detach().cpu().T.contiguous(), scale=scale, layer=LAYER, k=K, nmse=nmse), f"{ROOT}/sae_{mk}.pt")
