"""실습용 가상 세계 (실제 사실 아님): 지어낸 사람 64명과 도시 · 나라 · 직업 · 과일.

글은 낱말 단위로 띄어 쓰고, 이름은 두 글자를 따로 씁니다 (「가 윤」 = 토큰 2개).
성 8개 × 이름 8개를 모두 짝지었으므로, 누구인지는 두 토큰을 합쳐야만 알 수 있습니다. 예:
    가 윤 의 도시 는 물결시 .      가 윤 의 직업 은 의사 .      물결시 는 가람국 에 있다 .
    가 윤 의 나라 는 가람국 .       ← 「나라」 문장은 사람 48명만 학습 (16명은 두 단계 추론 시험용)
"""
import numpy as np

_A = "가나다라마바사아"
_B = "윤린민서준하온솔"
NAMES = [a + b for a in _A for b in _B]                     # 64명
CITIES = ["단풍시", "은하시", "물결시", "솔빛시", "바람시", "노을시", "구름시", "모래시"]
NATIONS = ["가람국", "누리국", "다솜국", "미르국"]
JOBS = ["요리사", "의사", "화가", "농부", "교사", "기자", "목수", "가수"]
FRUITS = ["사과", "포도", "귤", "배", "딸기", "수박", "복숭아", "자두"]
ATTRS = {"도시": ("city", "는"), "직업": ("job", "은"), "과일": ("fruit", "은")}
CITY_NATION = {c: NATIONS[i % 4] for i, c in enumerate(CITIES)}


def make_world(seed=45):
    rng = np.random.default_rng(seed)
    return {n: dict(city=CITIES[rng.integers(8)], job=JOBS[rng.integers(8)], fruit=FRUITS[rng.integers(8)]) for n in NAMES}


def sp(n):
    """「가윤」 → 「가 윤」 (토큰 2개)"""
    return n[0] + " " + n[1]


def fact(n, attr, w):
    key, j = ATTRS[attr]
    return f"{sp(n)} 의 {attr} {j} {w[n][key]} ."


def prompt(n, attr):
    """「가 윤 의 도시 는」 — 다음 낱말이 답. 주어 토큰은 1 · 2번 자리 (0번은 <s>)."""
    return f"{sp(n)} 의 {attr} {ATTRS[attr][1] if attr in ATTRS else '는'}"


def nation_fact(n, w):
    return f"{sp(n)} 의 나라 는 {CITY_NATION[w[n]['city']]} ."


NATION_TRAIN = NAMES[:48]                                    # 이 48명만 「나라」 문장을 봄


def corpus(w, n=6000, seed=0):
    """학습 글: 사람 사실 문장 2 ~ 4개를 섞어 이은 한 줄 (가끔 도시 → 나라 문장, 나라 문장)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        name = NAMES[rng.integers(64)]
        s = [fact(name, a, w) for a in ATTRS]
        if name in NATION_TRAIN and rng.random() < .5: s.append(nation_fact(name, w))
        rng.shuffle(s)
        s = s[:int(rng.integers(2, len(s) + 1))]
        if rng.random() < .3:
            c = CITIES[rng.integers(8)]; s.append(f"{c} 는 {CITY_NATION[c]} 에 있다 .")
        out.append(" ".join(s))
    return out


VOCAB = (["<pad>", "<s>", "</s>"] + list(_A) + list(_B) + CITIES + NATIONS + JOBS + FRUITS +
         ["의", "도시", "직업", "과일", "나라", "는", "은", "에", "있다", "."])


class Tok:
    """낱말 단위 tokenizer: 띄어쓰기로 자름."""
    def __init__(self):
        self.itos = VOCAB; self.stoi = {w: i for i, w in enumerate(VOCAB)}

    def __len__(self): return len(self.itos)

    def encode(self, text, bos=False, eos=False):
        return ([1] if bos else []) + [self.stoi[t] for t in text.split()] + ([2] if eos else [])

    def decode(self, ids): return " ".join(self.itos[i] for i in ids if i > 2)
