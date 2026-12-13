"""mrgkit: 지어낸 과제로 배우는 모델 병합 · 지속 학습 (한번에 끝내기 #51)."""
from .data import World, D_IN, D_FEAT, N_CLS
from .model import Trunk, head, pre_head
from .train import set_seed, fit, acc, loss_of, clone
from .merge import flat, load, task_vector, average, arithmetic, ties, dare, interpolate, sign_conflict
from .continual import fisher, ewc_penalty, sequential
