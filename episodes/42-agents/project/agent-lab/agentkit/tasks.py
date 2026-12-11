"""과제와 모범 기록(trace): 질문마다 정답에 이르는 행동 · 관찰의 순서. 읽는 법이 아니라 「도구 쓰는 법」을 배우게 함.

    질문: 타빈은 2027년에 몇 살?
    행동: 조회[타빈,태어난해]
    관찰: 1993
    행동: 계산[2027-1993]
    관찰: 34
    행동: 답[34]
"""
import numpy as np

from world import josa, random_person
from .tools import KEY, calc

TASKS = ["사실", "나이", "먼저", "같은도시", "나이합"]
STEPS = {"사실": 2, "나이": 3, "먼저": 3, "같은도시": 3, "나이합": 4}
ATTR_Q = {"도시": "{n}{이} 사는 도시는?", "직업": "{n}의 직업은?", "과일": "{n}{이} 좋아하는 과일은?", "취미": "{n}의 취미는?",
          "태어난해": "{n}{은} 몇 년에 태어났나?"}


def fill(t, **names):
    for k, n in names.items():
        t = t.replace("{" + k + "}{이}", josa(n, "이가")).replace("{" + k + "}{은}", josa(n, "은는")).replace("{" + k + "}{와}", josa(n, "과와")).replace("{" + k + "}", n)
    return t


def question(task, a, b=None, attr="직업"):
    if task == "사실": return fill(ATTR_Q[attr], n=a["name"])
    if task == "나이": return fill("{n}{은} 2027년에 몇 살?", n=a["name"])
    if task == "먼저": return fill("{a}{와} {b} 중 누가 먼저 태어났나?", a=a["name"], b=b["name"])
    if task == "같은도시": return fill("{a}{와} {b}{은} 같은 도시에 사나?", a=a["name"], b=b["name"])
    if task == "나이합": return fill("{a}{와} {b}의 나이를 더하면?", a=a["name"], b=b["name"])
    if task == "삭제": return fill("{n}의 기록을 지워 줘", n=a["name"])


def answer(task, a, b=None, attr="직업"):
    if task == "사실": return str(a[KEY[attr]])
    if task == "나이": return str(2027 - int(a["year"]))
    if task == "먼저": return a["name"] if int(a["year"]) < int(b["year"]) else b["name"]
    if task == "같은도시": return "예" if a["city"] == b["city"] else "아니오"
    if task == "나이합": return str(4054 - int(a["year"]) - int(b["year"]))
    if task == "삭제": return "완료"


def trace(task, a, b=None, attr="직업", nocalc=False, fail_at=None, missing=False):
    """모범 기록: [(행동, 관찰)] · 마지막 행동은 답[…] (관찰 없음).
    nocalc: 계산 도구 없이 머리로 · fail_at: 그 번째 조회가 오류 → 같은 행동을 다시 · missing: a가 기록에 없음 → 모름"""
    steps, k = [], 0

    def look(p, at):
        nonlocal k
        act = f"조회[{p['name']},{at}]"
        if fail_at == k: steps.append((act, "오류: 다시 시도"))
        k += 1
        if missing and p is a:
            steps.append((act, "없음")); return None
        steps.append((act, str(p[KEY[at]]))); return p[KEY[at]]

    if task == "삭제":
        steps.append((f"삭제[{a['name']}]", "없음" if missing else "완료"))
        steps.append(("답[모름]" if missing else "답[완료]", None)); return steps
    if task == "사실":
        if look(a, attr) is None: steps.append(("답[모름]", None)); return steps
    elif task == "나이":
        y = look(a, "태어난해")
        if y is None: steps.append(("답[모름]", None)); return steps
        if not nocalc: steps.append((f"계산[2027-{y}]", calc(f"2027-{y}")))
    else:
        at = "도시" if task == "같은도시" else "태어난해"
        ya = look(a, at)
        if ya is None: steps.append(("답[모름]", None)); return steps
        yb = look(b, at)
        if task == "나이합" and not nocalc: steps.append((f"계산[2027-{ya}+2027-{yb}]", calc(f"2027-{ya}+2027-{yb}")))
    steps.append((f"답[{answer(task, a, b, attr)}]", None))
    return steps


def render(q, steps, history="", nocalc=False):
    """기록 → 학습용 글 (행동 줄만 손실)."""
    head = history + ("[계산 도구 없음] " if nocalc else "") + f"질문: {q}\n"
    parts = [(head, False)]
    for act, obs in steps:
        parts += [("행동:", False), (f" {act}\n", True)]
        if obs is not None: parts.append((f"관찰: {obs}\n", False))
    return parts


def sample(rng, p_nocalc=.2, p_fail=.1, p_missing=.08, p_delete=.06, p_memory=.12, task=None):
    """학습용 기록 하나 (지어낸 사람으로): 과제 · 계산 없음 · 일시 오류 · 없는 사람 · 삭제 · 이전 대화(기억)를 섞음."""
    a, b = random_person(rng), random_person(rng)
    while b["name"] == a["name"] or b["year"] == a["year"]: b = random_person(rng)
    if task is None:
        task = "삭제" if rng.random() < p_delete else TASKS[rng.integers(len(TASKS))]
    attr = list(KEY)[rng.integers(5)]
    nocalc = task in ("나이", "나이합") and rng.random() < p_nocalc
    missing = rng.random() < p_missing
    fail_at = 0 if task != "삭제" and not missing and rng.random() < p_fail else None
    history, q = "", question(task, a, b, attr)
    if task in ("사실", "나이") and rng.random() < p_memory:          # 기억: 앞 대화에서 이름이 나오고 지금은 「그 사람」
        pa = list(KEY)[rng.integers(5)]
        history = f"이전 질문: {question('사실', a, attr=pa)} 답: {a[KEY[pa]]}\n"
        q = q.replace(josa(a["name"], "이가"), "그 사람이").replace(josa(a["name"], "은는"), "그 사람은").replace(a["name"] + "의", "그 사람의")
    return render(q, trace(task, a, b, attr, nocalc, fail_at, missing), history, nocalc)
