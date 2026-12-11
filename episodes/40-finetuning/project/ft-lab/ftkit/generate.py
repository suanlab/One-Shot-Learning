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


@torch.no_grad()
def sample(model, tok, prompt, temperature=1.0, gen=None, max_new=16):
    """온도 샘플링으로 답 하나 (합성 데이터 만들기용). temperature 0이면 그리디."""
    if temperature == 0: return answer(model, tok, prompt, max_new)
    model.eval()
    ids, stop, out = tok.encode(prompt, bos=True), tok.stoi[";"], []
    for _ in range(max_new):
        if len(ids) + len(out) >= model.ctx: break
        p = (model(torch.tensor([ids + out]))[0, -1] / temperature).softmax(-1)
        nxt = int(torch.multinomial(p, 1, generator=gen))
        if nxt == stop: break
        out.append(nxt)
    return tok.decode(out)
