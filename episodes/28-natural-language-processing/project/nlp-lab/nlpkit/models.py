"""자연어처리 모델: 순환 신경망 분류기 · 어텐션 seq2seq · 트랜스포머(직접 구현) · 미니 GPT · Word2Vec."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .text import PAD


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class RNNClassifier(nn.Module):
    """임베딩 → (양방향) RNN · LSTM · GRU → 마지막 은닉 상태 → 분류"""

    def __init__(self, vocab_size, emb=64, hidden=64, n_out=2, kind="lstm", bidirectional=True, dropout=.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind](emb, hidden, batch_first=True,
                                                                           bidirectional=bidirectional)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), n_out)

    def forward(self, ids, lens):
        x = self.drop(self.emb(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h                  # LSTM은 (h, c)
        h = torch.cat([h[-2], h[-1]], 1) if self.rnn.bidirectional else h[-1]
        return self.head(self.drop(h))


class Seq2Seq(nn.Module):
    """GRU 인코더 → (어텐션) → GRU 디코더. 숫자 → 한글 읽기 같은 「순서열 → 순서열」 변환"""

    def __init__(self, src_vocab, tgt_vocab, emb=32, hidden=64, attention=True):
        super().__init__()
        self.attention = attention
        self.src_emb = nn.Embedding(src_vocab, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb, padding_idx=PAD)
        self.enc = nn.GRU(emb, hidden, batch_first=True)
        self.dec = nn.GRU(emb + (hidden if attention else 0), hidden, batch_first=True)
        self.out = nn.Linear(hidden * (2 if attention else 1), tgt_vocab)

    def encode(self, src):
        enc_out, h = self.enc(self.src_emb(src))
        return enc_out, h, (src != PAD)

    def step(self, y_prev, h, enc_out, mask):
        e = self.tgt_emb(y_prev).unsqueeze(1)                   # (B, 1, E)
        if not self.attention:
            o, h = self.dec(e, h)
            return self.out(o.squeeze(1)), h, None
        score = (enc_out @ h[-1].unsqueeze(2)).squeeze(2)       # 점곱 점수 (B, S)
        score = score.masked_fill(~mask, -1e9)
        a = score.softmax(1)                                     # 어텐션 가중치
        ctx = (a.unsqueeze(1) @ enc_out)                        # 문맥 벡터 (B, 1, H)
        o, h = self.dec(torch.cat([e, ctx], 2), h)
        return self.out(torch.cat([o.squeeze(1), ctx.squeeze(1)], 1)), h, a

    def forward(self, src, tgt_in):
        """티처 포싱: 디코더 입력으로 정답(한 칸 밀린 것)을 넣어 한꺼번에 학습"""
        enc_out, h, mask = self.encode(src)
        logits = []
        for t in range(tgt_in.shape[1]):
            lg, h, _ = self.step(tgt_in[:, t], h, enc_out, mask)
            logits.append(lg)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, src, bos, eos, max_len=12):
        """매 걸음 가장 확률 높은 글자를 고름. 어텐션 가중치도 돌려줌"""
        self.eval()
        enc_out, h, mask = self.encode(src)
        y = torch.full((src.shape[0],), bos, dtype=torch.long)
        outs, atts = [], []
        for _ in range(max_len):
            lg, h, a = self.step(y, h, enc_out, mask)
            y = lg.argmax(1); outs.append(y); atts.append(a)
            if (y == eos).all():
                break
        return torch.stack(outs, 1), (torch.stack(atts, 1) if self.attention else None)


class MultiHeadSelfAttention(nn.Module):
    """셀프 어텐션을 머리 여러 개로: softmax(QKᵀ / √d) V"""

    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.last_attn = None

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)   # 각 (B, h, T, dk)
        score = q @ k.transpose(-2, -1) / math.sqrt(self.dk)                          # (B, h, T, T)
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        a = score.softmax(-1)
        self.last_attn = a.detach()
        out = (a @ v).transpose(1, 2).reshape(B, T, D)                                 # 머리들을 이어 붙임
        return self.proj(out)


class Block(nn.Module):
    """트랜스포머 블록 (사전 층 정규화): x + 어텐션(LN(x)), x + FFN(LN(x))"""

    def __init__(self, d, heads, ff=4, dropout=.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.ln1(x), mask))
        return x + self.drop(self.ff(self.ln2(x)))


def sinusoidal(max_len, d):
    """위치 인코딩: 짝수 차원은 sin, 홀수 차원은 cos, 차원마다 주기가 다름"""
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(max_len, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class TransformerClassifier(nn.Module):
    """토큰 → 임베딩 + 위치 → 블록 n개 → 토큰 벡터 평균으로 분류 (BERT식 인코더)"""

    def __init__(self, vocab_size, d=64, heads=4, layers=2, max_len=64, n_out=2, dropout=.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.register_buffer("pe", sinusoidal(max_len, d))
        self.blocks = nn.ModuleList(Block(d, heads, dropout=dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def features(self, ids):
        mask = (ids != PAD)[:, None, None, :]                    # 패딩 자리는 보지 않음
        x = self.emb(ids) + self.pe[:ids.shape[1]]
        for b in self.blocks:
            x = b(x, mask)
        return self.ln(x)

    def forward(self, ids, lens=None):
        h = self.features(ids)
        m = (ids != PAD).unsqueeze(2).float()
        return self.head((h * m).sum(1) / m.sum(1))            # 토큰 벡터 평균 (패딩 제외)


class MiniGPT(nn.Module):
    """다음 글자 맞히기 언어 모델: 인과 마스크(앞만 봄) 트랜스포머 디코더"""

    def __init__(self, vocab_size, d=96, heads=4, layers=3, max_len=48, dropout=.1):
        super().__init__()
        self.max_len = max_len
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)                     # GPT는 위치도 배움
        self.blocks = nn.ModuleList(Block(d, heads, dropout=dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight                      # 입력 · 출력 임베딩 공유

    def forward(self, ids):
        T = ids.shape[1]
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device))
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))
        for b in self.blocks:
            x = b(x, causal)
        return self.head(self.ln(x))                            # (B, T, V): 자리마다 다음 토큰 점수

    @torch.no_grad()
    def generate(self, ids, n_new, temperature=1.0, top_k=None, eos=None):
        self.eval()
        for _ in range(n_new):
            logits = self(ids[:, -self.max_len:])[:, -1] / temperature
            if top_k:
                v, _ = logits.topk(top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1), 1)
            ids = torch.cat([ids, nxt], 1)
            if eos is not None and (nxt == eos).all():
                break
        return ids


class SkipGram(nn.Module):
    """Word2Vec skip-gram + 네거티브 샘플링: 가운데 단어로 주변 단어를 맞힘"""

    def __init__(self, vocab_size, d=32):
        super().__init__()
        self.inp = nn.Embedding(vocab_size, d)
        self.out = nn.Embedding(vocab_size, d)
        nn.init.uniform_(self.inp.weight, -.5 / d, .5 / d); nn.init.zeros_(self.out.weight)

    def forward(self, center, context, negatives):
        c = self.inp(center)                                    # (B, d)
        pos = (c * self.out(context)).sum(1)
        neg = (self.out(negatives) @ c.unsqueeze(2)).squeeze(2)  # (B, k)
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(1)).mean()
