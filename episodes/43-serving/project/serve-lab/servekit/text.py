"""학습 글과 tokenizer: 지어낸 사람 수천 명의 문서를 이어 붙인 글 (글자 하나 = 토큰 하나)."""
import numpy as np

from world import random_person, sentence, ATTRS


def corpus(n_people=3000, seed=0):
    rng = np.random.default_rng(seed)
    docs = []
    for _ in range(n_people):
        p = random_person(rng)
        docs.append(" ".join(sentence(p, a) for a in ATTRS))
    return "\n".join(docs) + "\n"


class Chars:
    def __init__(self, text):
        self.itos = ["<pad>"] + sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, s):
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i > 0)

    def __len__(self):
        return len(self.itos)
