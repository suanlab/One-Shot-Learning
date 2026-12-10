"""그리디 디코딩 (KV 캐시)."""
import torch


@torch.no_grad()
def generate(model, ids, max_new=16, stop=2):
    model.eval()
    ids = list(ids)[-model.ctx:]
    caches = [dict() for _ in model.blocks]
    out, x, pos = [], torch.tensor([ids]), 0
    for _ in range(max_new):
        if pos + x.shape[1] > model.ctx: break
        nxt = int(model(x, caches, start=pos)[0, -1].argmax())
        if nxt == stop: break
        out.append(nxt); pos += x.shape[1]; x = torch.tensor([[nxt]])
    return out


def answer(model, tok, prompt, max_new=16):
    return tok.decode(generate(model, tok.encode(prompt, bos=True), max_new, stop=tok.stoi[";"]))
