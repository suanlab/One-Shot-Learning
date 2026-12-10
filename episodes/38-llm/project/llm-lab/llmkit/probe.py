"""지식 확인: 후보 문장들 중 모델이 가장 그럴듯하다고 보는 것 고르기 (로그 확률 비교)."""
import torch


@torch.no_grad()
def seq_logp(model, tok, text):
    ids = torch.tensor([tok.encode(text, bos=True)])
    lp = model(ids[:, :-1]).log_softmax(-1)[0]
    return float(lp.gather(1, ids[0, 1:, None]).sum())


def choose(model, tok, template, options):
    """template의 {}에 후보를 넣어 가장 확률 높은 후보 → (후보, 점수 목록)"""
    sc = [seq_logp(model, tok, template.format(o)) for o in options]
    return options[max(range(len(sc)), key=sc.__getitem__)], sc
