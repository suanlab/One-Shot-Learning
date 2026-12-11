"""LLM 심판(흉내): 질문 · 사실 · 답 두 개를 보고 더 맞는 쪽(A · B)을 고르는 작은 GPT.
학습 데이터에서 정답이 A 쪽에 더 자주 있으면 → 자리 편향을 배움."""
import numpy as np

from world import JOBS, CITIES, random_person
from .data import fill, ATTR_Q

JOBQ = ATTR_Q["job"][1]


def judge_item(rng, p_a=.5):
    p = random_person(rng)
    good = p["job"]
    bad = str(rng.choice([j for j in JOBS if j != good]))
    a_first = rng.random() < p_a
    A, B = (good, bad) if a_first else (bad, good)
    prompt = f"사실: {p['name']}의 직업은 {good}\n질문: {fill(JOBQ, p['name'])}\n답A: {A}\n답B: {B}\n판정:"
    return [(prompt, False), (" A;" if a_first else " B;", True)]


def judge_sampler(p_a=.5):
    return lambda rng: judge_item(rng, p_a)


def judge_prompt(name, fact_job, q_name, A, B):
    return f"사실: {name}의 직업은 {fact_job}\n질문: {fill(JOBQ, q_name)}\n답A: {A}\n답B: {B}\n판정:"
