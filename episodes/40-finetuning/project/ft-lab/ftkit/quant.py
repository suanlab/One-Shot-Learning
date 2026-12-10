"""가중치 양자화(흉내): 행마다 최댓값으로 눈금을 정해 b비트 정수로 반올림했다가 되돌림 (QLoRA의 「얼린 기본 모델을 4비트로」)."""
import torch
from torch import nn


@torch.no_grad()
def quantize_tensor(w, bits):
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax       # 행마다 눈금 (absmax)
    return (w / s).round().clamp(-qmax, qmax) * s


@torch.no_grad()
def quantize(model, bits=4):
    """블록 안 선형 층의 가중치를 b비트로 (임베딩 · 정규화는 그대로). → 바뀐 가중치 수."""
    n = 0
    for blk in model.blocks:
        for m in blk.modules():
            if type(m) is nn.Linear:
                m.weight.copy_(quantize_tensor(m.weight, bits)); n += m.weight.numel()
    return n


def memory_mb(n_params, bits):
    return n_params * bits / 8 / 2 ** 20
