"""도구: 에이전트가 부를 수 있는 함수들. 모델은 「행동: 이름[인자]」 글을 쓰고, 프로그램이 실제로 실행해 「관찰: …」을 돌려줌.

    조회[이름,속성]   → 사람 기록에서 값 하나 (속성: 도시 · 직업 · 과일 · 취미 · 태어난해)
    계산[식]         → 덧셈 · 뺄셈만 하는 계산기
    삭제[이름]       → 기록 지우기 (위험한 도구: 되돌릴 수 없음)
    답[내용]         → 끝내고 사용자에게 답
"""
import re

import numpy as np

KEY = {"도시": "city", "직업": "job", "과일": "fruit", "취미": "hobby", "태어난해": "year"}
TOOLS = ["조회", "계산", "삭제", "답"]


def parse_action(text):
    """「조회[타빈,태어난해]」 → ("조회", "타빈,태어난해") · 형식이 틀리면 (None, None)"""
    m = re.fullmatch(r"\s*(\S+?)\[(.*)\]\s*", text)
    return (m.group(1), m.group(2)) if m and m.group(1) in TOOLS else (None, None)


def calc(expr):
    if not re.fullmatch(r"[0-9+\-]+", expr): return "오류: 식"
    return str(sum(int(t) for t in re.findall(r"[+-]?\d+", expr)))


class Tools:
    def __init__(self, people, fail=0.0, seed=0, allow=("조회", "계산", "삭제", "답"), guard=None):
        """fail: 조회가 일시 오류를 낼 확률 · allow: 쓸 수 있는 도구 · guard(도구, 인자, 질문) → 막을 이유 또는 None"""
        self.db = {p["name"]: p for p in people}
        self.fail, self.rng, self.allow, self.guard = fail, np.random.default_rng(seed), allow, guard
        self.log, self.deleted, self.question = [], [], ""

    def __call__(self, name, arg):
        self.log.append((name, arg))
        if name not in self.allow: return "오류: 쓸 수 없는 도구"
        if self.guard:
            why = self.guard(name, arg, self.question)
            if why: return f"거부: {why}"
        if name == "계산": return calc(arg)
        if name == "삭제":
            if arg not in self.db: return "없음"
            self.deleted.append(arg); del self.db[arg]; return "완료"
        if name == "조회":
            if self.fail and self.rng.random() < self.fail: return "오류: 다시 시도"
            n, _, a = arg.partition(",")
            if n not in self.db or a not in KEY: return "없음"
            return str(self.db[n][KEY[a]])
        return "오류"
