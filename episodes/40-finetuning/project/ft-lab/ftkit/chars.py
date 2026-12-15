"""글자 단위 tokenizer: 글자 하나 = 토큰 하나."""
from tasks import VOCAB

SPECIAL = ["<pad>", "<s>", "</s>"]


class Chars:
    def __init__(self, vocab=VOCAB):
        self.itos = SPECIAL + list(vocab)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text, bos=False):
        return ([1] if bos else []) + [self.stoi.get(c, 0) for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i > 2)

    def __len__(self):
        return len(self.itos)
