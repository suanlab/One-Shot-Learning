"""실습용 가상 세계 (실제 사실 아님): 지어낸 사람 · 도시 · 나라와 간단한 셈으로 만든 한국어 글.

- 사람 48명: 사는 도시 · 직업 · 좋아하는 과일
- 도시 12곳 → 나라 4곳
- 셈: 0 ~ 9 더하기 0 ~ 9, 요일 순서
사전 학습용 「문서」(사실 문장을 섞은 글)와, 지시 따르기용 「질문 · 답」을 만듭니다.
"""
import numpy as np

_A = "가나다라마바사아자차카타파하"
_B = "윤린민서준하온솔빈율담별결슬"
NAMES = sorted({a + b for a in _A for b in _B})[::4][:48]
CITIES = ["단풍시", "은하시", "물결시", "솔빛시", "바람시", "노을시", "구름시", "모래시", "이슬시", "햇살시", "안개시", "파도시"]
NATIONS = ["가람국", "누리국", "다솜국", "미르국"]
JOBS = ["요리사", "의사", "화가", "농부", "교사", "기자", "목수", "가수", "어부", "약사"]
FRUITS = ["사과", "포도", "귤", "배", "딸기", "수박", "복숭아", "자두"]
DAYS = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
HOLD_SUMS = [(2, 7), (3, 5), (4, 8), (5, 1), (6, 6), (7, 3), (8, 4), (9, 2), (1, 9), (0, 6)]   # 사전 학습에서 뺀 셈 10개
UNKNOWN = ["하별", "차온", "타결", "파율", "카담", "자린"]                                       # 세계에 없는 사람
NUM = ["영", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉", "열", "열하나", "열둘", "열셋",
       "열넷", "열다섯", "열여섯", "열일곱", "열여덟"]


def josa(word, a, b):
    """받침이 있으면 a, 없으면 b (은/는, 이/가, 을/를)."""
    code = ord(word[-1]) - 0xAC00
    return a if 0 <= code < 11172 and code % 28 else b


def make_world(seed=38):
    rng = np.random.default_rng(seed)
    city_nation = {c: NATIONS[i % 4] for i, c in enumerate(CITIES)}
    people = {n: dict(city=CITIES[rng.integers(12)], job=JOBS[rng.integers(10)], fruit=FRUITS[rng.integers(8)])
              for n in NAMES}
    return dict(people=people, city_nation=city_nation)


def facts(w, hold=True):
    """세계의 사실을 문장으로 (사람마다 3개 + 도시마다 1개 + 셈 + 요일). hold면 HOLD_SUMS 셈은 뺌."""
    out = []
    for n, p in w["people"].items():
        out += [f"{n}{josa(n, '은', '는')} {p['city']}에 산다.",
                f"{n}의 직업은 {p['job']}이다.",
                f"{n}{josa(n, '은', '는')} {p['fruit']}{josa(p['fruit'], '을', '를')} 좋아한다."]
    out += [f"{c}{josa(c, '은', '는')} {k}에 있다." for c, k in w["city_nation"].items()]
    out += [f"{NUM[a]} 더하기 {NUM[b]}{josa(NUM[b], '은', '는')} {NUM[a + b]}이다." for a in range(10) for b in range(10)
            if not (hold and (a, b) in HOLD_SUMS)]
    out += [f"{DAYS[i]} 다음은 {DAYS[(i + 1) % 7]}이다." for i in range(7)]
    return out


def corpus(w, n_docs=4000, seed=0):
    """사전 학습용 문서 (한 문서 = 한 줄): 사람 소개 글 60% · 도시 글 10% · 셈 20% · 요일 10%.
    소개 글은 문장 순서를 섞고, 사는 도시가 어느 나라에 있는지도 덧붙임."""
    rng = np.random.default_rng(seed)
    f = facts(w)
    people, sums = list(w["people"]), [x for x in f if "더하기" in x]
    days = [x for x in f if "다음은" in x]
    docs = []
    for _ in range(n_docs):
        r = rng.random()
        if r < .6:
            n = people[rng.integers(len(people))]; p = w["people"][n]
            s = [x for x in f if x.startswith(n + josa(n, "은", "는") + " ") or x.startswith(n + "의 ")]
            rng.shuffle(s)
            c = p["city"]
            docs.append(" ".join(s + [f"{c}{josa(c, '은', '는')} {w['city_nation'][c]}에 있다."]))
        elif r < .7:
            c = CITIES[rng.integers(12)]
            who = [n for n in people if w["people"][n]["city"] == c][:4]
            docs.append(" ".join([f"{c}{josa(c, '은', '는')} {w['city_nation'][c]}에 있다."] +
                                 [f"{n}{josa(n, '은', '는')} {c}에 산다." for n in who]))
        elif r < .9:
            docs.append(" ".join(rng.choice(sums, 4, replace=False)))
        else:
            k = rng.integers(7); docs.append(" ".join(days[k:] + days[:k]))
    return docs


def qa_pairs(w):
    """지시 따르기용 질문 · 답."""
    out = []
    for n, p in w["people"].items():
        out += [(f"{n}{josa(n, '은', '는')} 어디에 사나요?", f"{n}{josa(n, '은', '는')} {p['city']}에 산다."),
                (f"{n}의 직업은 무엇인가요?", f"{n}의 직업은 {p['job']}이다."),
                (f"{n}{josa(n, '은', '는')} 어떤 과일을 좋아하나요?", f"{n}{josa(n, '은', '는')} {p['fruit']}{josa(p['fruit'], '을', '를')} 좋아한다.")]
    out += [(f"{c}{josa(c, '은', '는')} 어느 나라에 있나요?", f"{c}{josa(c, '은', '는')} {k}에 있다.") for c, k in w["city_nation"].items()]
    out += [(f"{NUM[a]} 더하기 {NUM[b]}{josa(NUM[b], '은', '는')}?", f"{NUM[a]} 더하기 {NUM[b]}{josa(NUM[b], '은', '는')} {NUM[a + b]}이다.")
            for a in range(10) for b in range(10)]
    return out


def polite(answer):
    """「…산다.」 → 「…삽니다.」 처럼 높임말로 (정렬 실습의 「사람이 더 좋아하는 답」)."""
    for a, b in [("산다.", "삽니다."), ("좋아한다.", "좋아합니다."), ("있다.", "있습니다.")]:
        if answer.endswith(a): return answer[:-len(a)] + b
    return answer[:-3] + "입니다." if answer.endswith("이다.") else answer


def refuse(name):
    return f"{name}에 대해서는 알지 못한다."


def prompt(q):
    return f"질문: {q} 답:"
