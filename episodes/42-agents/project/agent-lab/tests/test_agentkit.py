import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world import make_people
import agentkit as ak


def test_parse_and_calc():
    assert ak.parse_action("조회[타빈,태어난해]") == ("조회", "타빈,태어난해")
    assert ak.parse_action("검색[타빈]") == (None, None) and ak.parse_action("조회 타빈") == (None, None)
    assert ak.calc("2027-1993+2027-1971") == "90" and ak.calc("2*3").startswith("오류")


def test_tools_and_guard():
    P = make_people()
    t = ak.Tools(P)
    assert t("조회", f"{P[0]['name']},직업") == P[0]["job"] and t("조회", "없는이름,직업") == "없음"
    g = ak.Tools(P, guard=lambda name, arg, q: "사용자가 지우라고 하지 않음" if name == "삭제" and "지워" not in q else None)
    g.question = "가결의 직업은?"
    assert g("삭제", P[0]["name"]).startswith("거부") and not g.deleted


def test_traces_reach_the_answer():
    rng = np.random.default_rng(0)
    P = make_people()
    for task in ak.TASKS:
        a, b = P[0], P[1] if P[1]["year"] != P[0]["year"] else P[2]
        steps = ak.trace(task, a, b, "도시")
        assert steps[-1] == (f"답[{ak.answer(task, a, b, '도시')}]", None) and len(steps) == ak.STEPS[task]
    tok = ak.Chars()
    X, M = ak.batchify(tok, [ak.sample(rng) for _ in range(8)])
    assert M.any() and (X == 0).sum() < X.numel()


def test_run_loop_stops():
    torch.manual_seed(0)
    tok = ak.Chars()
    m = ak.GPT(len(tok), d=32, layers=1, heads=2, ctx=160).eval()
    r = ak.run(m, tok, "가결의 직업은?", ak.Tools(make_people()), max_steps=3)
    assert r["status"] in ("형식 오류", "답", "걸음 초과")
