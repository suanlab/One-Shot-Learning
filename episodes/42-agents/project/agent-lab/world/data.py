"""실습용 가상 세계 (실제 데이터 아님): 지어낸 사람 130명의 사실 (#41과 같은 세계, 에이전트는 문서 대신 조회 도구로 봄).

- 사람마다 사실 다섯 가지(사는 도시 · 직업 · 좋아하는 과일 · 취미 · 태어난 해)를 문장 다섯 개로 적은 문서 하나
- 질문은 같은 뜻을 여러 말로 (「어디에 사나요?」 · 「거주지는?」 …) → 문서와 낱말이 겹치지 않는 질문도 있음
- 앞 90명은 학습용(임베딩 모델 · 읽는 모델), 뒤 40명은 시험용 (모델이 한 번도 못 본 사람, 이름 첫 글자도 처음 봄)
"""
import numpy as np

CITIES = ["물결시", "바람시", "구름시", "햇살시", "별빛시", "이슬시", "노을시", "안개시", "단풍시", "솔숲시", "호수시", "언덕시"]
JOBS = ["교사", "의사", "요리사", "화가", "기자", "농부", "목수", "약사", "작가", "경찰"]
FRUITS = ["사과", "배", "포도", "귤", "감", "복숭아", "딸기", "수박"]
HOBBIES = ["등산", "낚시", "독서", "요리", "수영", "바둑", "그림", "노래"]
ATTRS = ["city", "job", "fruit", "hobby", "year"]
ATTR_NAMES = {"city": "도시", "job": "직업", "fruit": "과일", "hobby": "취미", "year": "태어난 해"}
N_PEOPLE, N_TRAIN = 130, 90
FIRST = list("가나다라마바사아자차카타파하")
SECOND = list("결람윤솔온별린찬빈율담슬")


def _final(s):
    c = ord(s[-1]) - 0xAC00
    return 0 if not 0 <= c < 11172 else c % 28                # 받침 번호 (0이면 받침 없음, 8이면 ㄹ)


def josa(word, pair):
    """josa("가결", "은는") → "가결은" · pair: 은는 · 이가 · 을를 · 으로로 · 이다다"""
    f = _final(word) if not word[-1].isdigit() else (0 if word[-1] in "2459" else 1)
    if pair == "으로로": return word + ("로" if f in (0, 8) else "으로")
    if pair == "이다다": return word + ("이다" if f else "다")
    a, b = pair[0], pair[1]
    return word + (a if f else b)


def make_people(seed=0):
    rng = np.random.default_rng(seed)
    train_names = [a + b for a in FIRST[:9] for b in SECOND]          # 학습용 사람과 시험용 사람은 이름 첫 글자가 다름
    test_names = [a + b for a in FIRST[9:] for b in SECOND]           # → 시험 때 처음 보는 글자의 이름 (드문 고유 명사)
    rng.shuffle(train_names); rng.shuffle(test_names)
    names = train_names[:N_TRAIN] + test_names[:N_PEOPLE - N_TRAIN]
    people = []
    for i, n in enumerate(names):
        people.append(dict(id=i, name=n, city=str(rng.choice(CITIES)), job=str(rng.choice(JOBS)), fruit=str(rng.choice(FRUITS)),
                           hobby=str(rng.choice(HOBBIES)), year=str(int(rng.integers(1970, 2006))), style=int(rng.integers(0, 2))))
    return people


ALL_NAMES = [a + b for a in FIRST for b in SECOND]


def random_person(rng, pid=-1):
    """읽는 모델 학습용: 이름 · 사실을 아무렇게나 지은 사람 (특정 사람을 외우지 않고 「읽는 법」만 배우게)."""
    return dict(id=pid, name=str(rng.choice(FIRST)) + str(rng.choice(SECOND)), city=str(rng.choice(CITIES)), job=str(rng.choice(JOBS)),
                fruit=str(rng.choice(FRUITS)), hobby=str(rng.choice(HOBBIES)), year=str(int(rng.integers(1970, 2006))),
                style=int(rng.integers(0, 2)))


def sentence(p, attr, style=None):
    n, v = p["name"], p[attr]
    s = p["style"] if style is None else style
    if attr == "city": return [f"{josa(n, '은는')} {v}에 산다.", f"{josa(n, '은는')} {v}에서 살고 있다."][s]
    if attr == "job": return [f"{n}의 직업은 {josa(v, '이다다')}.", f"{josa(n, '은는')} {josa(v, '으로로')} 일한다."][s]
    if attr == "fruit": return [f"{josa(n, '은는')} {josa(v, '을를')} 좋아한다.", f"{josa(n, '이가')} 즐겨 먹는 과일은 {josa(v, '이다다')}."][s]
    if attr == "hobby": return [f"{n}의 취미는 {josa(v, '이다다')}.", f"{josa(n, '은는')} 쉬는 날 {josa(v, '을를')} 즐긴다."][s]
    if attr == "year": return [f"{josa(n, '은는')} {v}년에 태어났다.", f"{josa(n, '이가')} 태어난 해는 {v}년이다."][s]


def documents(people):
    """사람마다 문서 하나 = 문장 다섯 개. → [{"id", "person", "text", "sents": [(attr, 문장)]}]"""
    docs = []
    for p in people:
        sents = [(a, sentence(p, a)) for a in ATTRS]
        docs.append(dict(id=p["id"], person=p["id"], text=" ".join(s for _, s in sents), sents=sents))
    return docs


Q = {"city": ["{n}{은} 어디에 사나요?", "{n}의 거주지는?", "{n}{이} 사는 도시는?"],
     "job": ["{n}의 직업은?", "{n}{은} 무슨 일을 하나요?", "{n}의 생업은?"],
     "fruit": ["{n}{이} 좋아하는 과일은?", "{n}{은} 어떤 과일을 즐겨 먹나요?", "{n}의 최애 과일은?"],
     "hobby": ["{n}의 취미는?", "{n}{은} 여가에 무엇을 하나요?", "{n}{은} 시간이 나면 뭘 하나요?"],
     "year": ["{n}{은} 몇 년에 태어났나요?", "{n}의 출생 연도는?", "{n}{은} 언제 태어났나요?"]}


def questions(people, ids=None):
    """→ [{"q", "answer", "person", "attr", "form"}] · form 0 · 1 · 2 = 질문 표현"""
    out = []
    for p in people:
        if ids is not None and p["id"] not in ids: continue
        n = p["name"]
        for a in ATTRS:
            for k, t in enumerate(Q[a]):
                q = t.replace("{n}{은}", josa(n, "은는")).replace("{n}{이}", josa(n, "이가")).replace("{n}", n)
                out.append(dict(q=q, answer=p[a], person=p["id"], attr=a, form=k))
    return out
