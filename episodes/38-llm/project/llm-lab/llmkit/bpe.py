"""글자 단위 BPE(Byte Pair Encoding) tokenizer: 가장 자주 붙어 나오는 두 조각을 하나로 합치기를 반복."""
from collections import Counter

SP = "▁"                                    # 낱말 앞 띄어쓰기 표시
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>"]


class BPE:
    def __init__(self):
        self.merges, self.itos, self.stoi = [], list(SPECIAL), {s: i for i, s in enumerate(SPECIAL)}

    @staticmethod
    def _words(text):
        return [SP + w for w in text.split()]

    def train(self, texts, n_merges=300, verbose=False):
        """→ self. 학습 기록: self.history = [(합친 쌍, 횟수, 그때의 총 토큰 수)]"""
        freq = Counter(w for t in texts for w in self._words(t))
        words = {w: list(w) for w in freq}
        for ch in sorted({c for w in words.values() for c in w}):
            self._add(ch)
        self.history = []
        for _ in range(n_merges):
            pairs = Counter()
            for w, toks in words.items():
                for a, b in zip(toks, toks[1:]):
                    pairs[a, b] += freq[w]
            if not pairs: break
            (a, b), c = pairs.most_common(1)[0]
            if c < 2: break
            self.merges.append((a, b)); self._add(a + b)
            for w, toks in words.items():
                words[w] = self._merge(toks, a, b)
            self.history.append(((a, b), c, sum(len(t) * freq[w] for w, t in words.items())))
        return self

    def _add(self, tok):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos); self.itos.append(tok)

    @staticmethod
    def _merge(toks, a, b):
        out, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(toks[i]); i += 1
        return out

    def tokenize(self, text):
        out = []
        for w in self._words(text):
            toks = list(w)
            for a, b in self.merges:
                if len(toks) == 1: break
                toks = self._merge(toks, a, b)
            out += toks
        return out

    def encode(self, text, bos=False, eos=False):
        ids = [self.stoi.get(t, 3) for t in self.tokenize(text)]
        return ([1] if bos else []) + ids + ([2] if eos else [])

    def decode(self, ids):
        toks = []
        for i in ids:
            if i == 2: break
            if i >= len(SPECIAL): toks.append(self.itos[i])
        return "".join(toks).replace(SP, " ").strip()

    def __len__(self):
        return len(self.itos)

    def state(self):
        return {"merges": self.merges, "itos": self.itos}

    @classmethod
    def load(cls, st):
        t = cls(); t.merges = [tuple(m) for m in st["merges"]]; t.itos = list(st["itos"])
        t.stoi = {s: i for i, s in enumerate(t.itos)}
        return t
