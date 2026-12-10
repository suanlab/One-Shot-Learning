"""예측 모델: 입력 x (배치, L, 채널) → 출력 (배치, H). 채널 0이 예측할 값입니다."""
import torch
from torch import nn
from torch.nn import functional as F


def count_params(m, trainable=True):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)


class MLPForecaster(nn.Module):
    def __init__(self, L, n_in, H, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(L * n_in, hidden), nn.ReLU(), nn.Linear(hidden, H))

    def forward(self, x):
        return self.net(x)


class LSTMForecaster(nn.Module):
    """지난 L시간을 차례로 읽고, 마지막 은닉 상태에서 다음 H시간을 한꺼번에 냄 (직접 다중 출력)."""

    def __init__(self, n_in, H, hidden=48, layers=1):
        super().__init__()
        self.rnn = nn.LSTM(n_in, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, H)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x):                       # x: (B, C, T) — 왼쪽(과거)만 채워 미래를 보지 않음
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, p=.1):
        super().__init__()
        self.c1, self.c2 = CausalConv(c_in, c_out, k, dilation), CausalConv(c_out, c_out, k, dilation)
        self.drop = nn.Dropout(p)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.c1(x)))
        h = self.drop(F.relu(self.c2(h)))
        return F.relu(h + self.skip(x))


class TCN(nn.Module):
    """팽창 인과 합성곱: 팽창 1, 2, 4, 8 …로 쌓아 수용 영역을 지수적으로 넓힘."""

    def __init__(self, n_in, H, ch=32, k=3, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        blocks, c = [], n_in
        for d in dilations:
            blocks.append(TCNBlock(c, ch, k, d)); c = ch
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(ch, H)
        self.receptive = 1 + 2 * (k - 1) * sum(dilations)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))
        return self.head(h[:, :, -1])


class DLinear(nn.Module):
    """이동 평균으로 추세 · 나머지를 나누고, 각각 선형층 하나로 L → H (채널 0만 사용)."""

    def __init__(self, L, H, kernel=25):
        super().__init__()
        self.k = kernel
        self.trend, self.season = nn.Linear(L, H), nn.Linear(L, H)

    def forward(self, x):
        s = x[:, :, 0]
        pad = (self.k - 1) // 2
        t = F.avg_pool1d(F.pad(s[:, None], (pad, pad), mode="replicate"), self.k, stride=1)[:, 0]
        return self.trend(t) + self.season(s - t)


class PatchTST(nn.Module):
    """조각(패치)을 토큰으로: L시간을 길이 P 조각으로 잘라 트랜스포머 인코더에 넣음 (채널 0만 사용).
    RevIN: 창마다 평균 · 표준편차로 정규화했다가 출력에서 되돌림."""

    def __init__(self, L, H, patch=24, stride=12, d=48, heads=4, layers=2, p=.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.n = (L - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.randn(1, self.n, d) * .02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Linear(self.n * d, H)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        s = x[:, :, 0]
        mu, sd = s.mean(1, keepdim=True), s.std(1, keepdim=True) + 1e-5
        z = ((s - mu) / sd).unfold(1, self.patch, self.stride)      # (B, 조각 수, P)
        h = self.encoder(self.drop(self.embed(z) + self.pos))
        return self.head(h.flatten(1)) * sd + mu
