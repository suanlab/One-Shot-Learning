"""모델: 로그 Mel CNN 분류기 · CTC 음성 인식기 · 작은 TTS (토큰 → Mel)."""
import torch
from torch import nn


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def spec_augment(x, max_f=8, max_t=10, n=2):
    """SpecAugment: 로그 Mel (B, 1, Mel, 시간)에서 주파수 띠 · 시간 띠를 무작위로 가림."""
    x = x.clone()
    B, _, Fm, T = x.shape
    for b in range(B):
        for _ in range(n):
            f = int(torch.randint(0, max_f + 1, (1,))); f0 = int(torch.randint(0, max(1, Fm - f), (1,)))
            t = int(torch.randint(0, max_t + 1, (1,))); t0 = int(torch.randint(0, max(1, T - t), (1,)))
            x[b, :, f0:f0 + f] = 0; x[b, :, :, t0:t0 + t] = 0
    return x


def _block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(), nn.MaxPool2d(2))


class AudioCNN(nn.Module):
    """로그 Mel spectrogram을 흑백 그림처럼: 합성곱 3단계 → 전역 평균 풀링 → 분류."""

    def __init__(self, n_out=6, ch=(16, 32, 64)):
        super().__init__()
        self.stages = nn.Sequential(*[_block(a, b) for a, b in zip((1,) + ch[:-1], ch)])
        self.head = nn.Linear(ch[-1], n_out)

    def forward(self, x):
        return self.head(self.stages(x).mean((2, 3)))


class CTCModel(nn.Module):
    """로그 Mel (B, Mel, T) → 1차원 합성곱 → 양방향 GRU → 프레임마다 (빈칸 + 글자) 점수."""

    def __init__(self, n_mels=64, n_tokens=6, hidden=96):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_mels, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
                                  nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU())
        self.rnn = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_tokens)

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)
        h, _ = self.rnn(h)
        return self.out(h).log_softmax(-1)          # (B, T, 토큰)


class TinyTTS(nn.Module):
    """작은 TTS: 프레임마다 소리 토큰(쉼 · 모음) + 음높이 → 합성곱 → 로그 Mel (B, Mel, T)."""

    def __init__(self, n_tokens=6, n_mels=64, d=96):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, d)
        self.pitch = nn.Linear(1, d)
        self.net = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.ReLU(), nn.Conv1d(d, d, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(d, n_mels, 5, padding=2))

    def forward(self, tokens, f0):
        h = self.emb(tokens) + self.pitch(f0[..., None])
        return self.net(h.transpose(1, 2))
