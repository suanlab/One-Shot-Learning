"""가상 영화 리뷰 만들기: 측면(연기 · 스토리 …) + 조사 + 평가어 + 부정 · 대조(「~지만」)를 섞어
「단어만 세면 틀리고, 순서를 봐야 맞히는」 문장을 만듭니다. 실제 리뷰가 아닌 실습용 가상 데이터입니다."""
import random

import pandas as pd

ASPECTS = {
    "연기": ["배우 연기", "주인공 연기", "배우들 연기", "조연 연기"],
    "스토리": ["스토리", "줄거리", "이야기", "각본"],
    "영상": ["영상미", "화면", "색감", "촬영"],
    "음악": ["음악", "OST", "배경 음악", "사운드"],
    "결말": ["결말", "마지막 장면", "엔딩", "반전"],
    "연출": ["연출", "전개", "편집", "액션"],
}
# (끝맺음, 「~지만」 꼴, 부정에 쓰는 어간 또는 None)
POS = [("좋았다", "좋았지만", "좋"), ("훌륭했다", "훌륭했지만", "훌륭하"), ("인상적이었다", "인상적이었지만", None),
       ("감동적이었다", "감동적이었지만", None), ("완벽했다", "완벽했지만", "완벽하"), ("신선했다", "신선했지만", "신선하"),
       ("탄탄했다", "탄탄했지만", "탄탄하"), ("최고였다", "최고였지만", None), ("재미있었다", "재미있었지만", "재미있"),
       ("멋졌다", "멋졌지만", "멋지"), ("아름다웠다", "아름다웠지만", None), ("몰입감 있었다", "몰입감 있었지만", None)]
NEG = [("지루했다", "지루했지만", "지루하"), ("아쉬웠다", "아쉬웠지만", None), ("별로였다", "별로였지만", None),
       ("최악이었다", "최악이었지만", None), ("엉성했다", "엉성했지만", "엉성하"), ("뻔했다", "뻔했지만", "뻔하"),
       ("실망스러웠다", "실망스러웠지만", None), ("어색했다", "어색했지만", "어색하"), ("유치했다", "유치했지만", "유치하"),
       ("산만했다", "산만했지만", "산만하"), ("허술했다", "허술했지만", "허술하"), ("답답했다", "답답했지만", "답답하")]
ADV = ["", "", "", "정말 ", "너무 ", "꽤 ", "진짜 ", "생각보다 "]
OVERALL = {1: ["다시 보고 싶다", "강력 추천합니다", "별 다섯 개", "시간 가는 줄 몰랐다", "또 보러 갈 거다"],
           0: ["시간이 아까웠다", "추천하지 않는다", "별 한 개", "돈이 아깝다", "중간에 나오고 싶었다"]}
TAIL = ["", "", "", "", " ㅎㅎ", " ㅠㅠ", "!!", "...", " 👍"]


def _josa(word: str, pair: str) -> str:
    """받침이 있으면 앞 글자(은 · 이), 없으면 뒤 글자(는 · 가)"""
    ch = word[-1]
    has = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    if ch.isascii():
        has = ch.upper() in "LMNR"
    return word + (pair[0] if has else pair[1])


def _clause(rng, pol, contrast=False):
    """측면 + 조사 + 평가어 하나. 부정(「~지 않았다」)은 극성을 뒤집습니다."""
    aspect = rng.choice(list(ASPECTS))
    phrase = rng.choice(ASPECTS[aspect])
    subj = _josa(phrase, rng.choice(["은는", "이가"]))
    negate = rng.random() < .22
    pool = (NEG if pol == 1 else POS) if negate else (POS if pol == 1 else NEG)
    pool = [p for p in pool if p[2]] if negate else pool
    final, jiman, stem = rng.choice(pool)
    if negate:
        pred = f"{rng.choice(['', '전혀 ', '그다지 '])}{stem}지 않았" + ("지만" if contrast else "다")
    else:
        pred = rng.choice(ADV) + (jiman if contrast else final)
    return aspect, phrase, f"{subj} {pred}", negate


def make_reviews(n: int = 6000, seed: int = 28, noise: float = .03) -> pd.DataFrame:
    """가상 리뷰 n개: text · label(1 긍정, 0 부정) · kind(문장 꼴) · aspects · negated"""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        label = rng.randint(0, 1)
        r = rng.random()
        if r < .35:                                   # 한 마디
            a, p, c, ng = _clause(rng, label); parts, kind, asp, negs = [c], "단문", [p], ng
        elif r < .55:                                 # 같은 방향 두 마디
            a1, p1, c1, n1 = _clause(rng, label); a2, p2, c2, n2 = _clause(rng, label)
            parts, kind, asp, negs = [c1[:-1] + "고", c2], "나열", [p1, p2], n1 or n2
            if c1.endswith("다"):
                parts[0] = c1[:-1] + "고"
        elif r < .85:                                 # 「A는 좋았지만 B가 별로였다」 → 뒤가 결론
            if rng.random() < .35:
                a1, p1, c1, n1 = _clause(rng, 1 - label, contrast=True); a2, p2, c2, n2 = _clause(rng, label)
                parts = [c1, c2]
            else:                                     # 「A는 좋았다. 하지만 B가 별로였다.」: 단어는 같고 순서만 다름
                a1, p1, c1, n1 = _clause(rng, 1 - label); a2, p2, c2, n2 = _clause(rng, label)
                parts = [c1 + ".", rng.choice(["하지만", "그런데", "그러나"]), c2]
            kind, asp, negs = "대조", [p1, p2], n1 or n2
        else:                                         # 마디 + 총평
            a1, p1, c1, n1 = _clause(rng, label)
            parts, kind, asp, negs = [c1 + ".", rng.choice(OVERALL[label])], "총평", [p1], n1
        text = " ".join(parts).replace("..", ".") + rng.choice(TAIL)
        y = label if rng.random() > noise else 1 - label
        rows.append(dict(text=text, label=y, kind=kind, aspects=asp, negated=negs))
    return pd.DataFrame(rows)


DIG = "영일이삼사오육칠팔구"


def _under_10000(n: int) -> str:
    out = ""
    for unit, name in [(1000, "천"), (100, "백"), (10, "십"), (1, "")]:
        d, n = divmod(n, unit)
        if d:
            out += ("" if d == 1 and name else DIG[d]) + name
    return out


def korean_number(n: int) -> str:
    """정수(0 ~ 99,999,999)를 한글로 읽기: 12345 → 만이천삼백사십오 (자리 앞 「일」은 생략)"""
    if n == 0:
        return "영"
    high, low = divmod(n, 10000)
    return (("" if high == 1 else _under_10000(high)) + "만" if high else "") + _under_10000(low)


def make_number_pairs(n: int = 20000, seed: int = 28, max_n: int = 99_999_999):
    """(숫자 문자열, 한글 읽기) 쌍: 자릿수가 고르게 섞이도록 뽑음"""
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        k = rng.randint(1, len(str(max_n)))
        v = rng.randint(10 ** (k - 1) if k > 1 else 0, min(10 ** k - 1, max_n))
        pairs.append((str(v), korean_number(v)))
    return pairs
