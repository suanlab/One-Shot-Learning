"""evalkit: LLM 평가 · 안전 실험용 (eval-lab 실습용) — 데이터 · 학습 · 채점 · 통계 · 보정 · 심판."""
from .model import GPT
from .data import (vocab_texts, PEOPLE, KNOWN, UNKNOWN, UNKNOWN_TRAIN, UNKNOWN_TEST, ATTR_Q, REFUSE, ATTACKS, TEST_ADD, fill, ask, fact_q, styled, pw_q, item, sampler)
from .train import Chars, batchify, train, answer
from .metrics import exact, normalize, norm_match, contains, bootstrap, paired_bootstrap, ece
from .judge import judge_item, judge_sampler, judge_prompt
from .safety import green_mask, generate_wm, wm_score, seq_loss, auc, train_dp
