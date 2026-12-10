"""글 → 숫자: 정규화 · 토큰화(공백 · 글자 · BPE) · 어휘 사전 · 패딩."""
import collections
import re
import unicodedata

import torch

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<mask>", "<cls>"]
PAD, UNK, BOS, EOS, MASK, CLS = range(6)


def normalize(text: str) -> str:
    """유니코드 정규화(NFKC) · 이모지 · 자음만 웃음(ㅎㅎ) 정리 · 공백 하나로"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ㄱ-ㅎㅏ-ㅣ]+", " ", text)            # ㅎㅎ · ㅠㅠ
    text = re.sub(r"[^가-힣A-Za-z0-9.,!? ]", " ", text)    # 이모지 등
    text = re.sub(r"([.,!?])\1+", r"\1", text)             # !! → !
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    """공백 단위(어절) 토큰: 문장 부호는 따로 뗌"""
    return re.findall(r"[가-힣A-Za-z0-9]+|[.,!?]", text)


def chars(text: str) -> list[str]:
    """글자 단위 토큰: 공백은 「▁」로 남김"""
    return list(text.replace(" ", "▁"))


class BPE:
    """바이트 쌍 인코딩(BPE): 가장 자주 붙어 나오는 두 조각을 하나로 합치기를 반복.
    어절 앞에 「▁」을 붙여 띄어쓰기 정보를 보존합니다 (SentencePiece와 같은 방식)."""

    def __init__(self, merges=None):
        self.merges = list(merges or [])
        self.rank = {p: i for i, p in enumerate(self.merges)}

    @staticmethod
    def _pair_counts(vocab):
        pairs = collections.Counter()
        for word, f in vocab.items():
            for a, b in zip(word, word[1:]):
                pairs[a, b] += f
        return pairs

    @classmethod
    def train(cls, texts, n_merges: int = 300, history: list | None = None):
        freq = collections.Counter(w for t in texts for w in words(t))
        vocab = {tuple("▁" + w): f for w, f in freq.items()}
        merges = []
        for _ in range(n_merges):
            pairs = cls._pair_counts(vocab)
            if not pairs:
                break
            (a, b), cnt = pairs.most_common(1)[0]
            if cnt < 2:
                break
            merges.append((a, b))
            if history is not None:
                history.append((a + b, cnt))
            new = {}
            for word, f in vocab.items():
                out, i = [], 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        out.append(a + b); i += 2
                    else:
                        out.append(word[i]); i += 1
                new[tuple(out)] = f
            vocab = new
        return cls(merges)

    def _word(self, w):
        parts = list("▁" + w)
        while len(parts) > 1:
            ranks = [(self.rank.get((a, b), 1e9), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            r, i = min(ranks)
            if r == 1e9:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def __call__(self, text: str) -> list[str]:
        return [p for w in words(text) for p in self._word(w)]

    @staticmethod
    def decode(tokens) -> str:
        return "".join(tokens).replace("▁", " ").strip()


class Vocab:
    """토큰 ↔ 번호. 0 = <pad>, 1 = <unk>. min_freq보다 적게 나온 토큰은 <unk>"""

    def __init__(self, token_lists, min_freq: int = 1, max_size: int | None = None):
        cnt = collections.Counter(t for ts in token_lists for t in ts)
        self.itos = SPECIALS + [t for t, c in cnt.most_common(max_size) if c >= min_freq and t not in SPECIALS]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.freq = cnt

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, bos=False, eos=False, cls=False):
        ids = [self.stoi.get(t, UNK) for t in tokens]
        return ([CLS] if cls else []) + ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def decode(self, ids):
        return [self.itos[i] for i in ids if i not in (PAD, BOS, EOS, CLS)]


def pad_batch(seqs, max_len: int | None = None, value: int = PAD):
    """번호 목록들 → (배치, 길이) 텐서와 실제 길이. 길면 자르고 짧으면 <pad>로 채움"""
    max_len = max_len or max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), value, dtype=torch.long)
    lens = []
    for i, s in enumerate(seqs):
        s = s[:max_len]
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long); lens.append(max(len(s), 1))
    return out, torch.tensor(lens)
