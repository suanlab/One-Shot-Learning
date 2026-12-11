"""양자화: 선형 층 가중치를 8비트 정수로 (파이토치 동적 양자화) · 모델 크기 재기."""
import io
import warnings

import torch
from torch import nn


def int8(model):
    from torch.ao.quantization import quantize_dynamic
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    return buf.tell() / 2 ** 20
