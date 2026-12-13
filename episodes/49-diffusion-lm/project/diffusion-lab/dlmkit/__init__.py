"""dlmkit: 덧셈 문장으로 배우는 확산 언어 모델 (한번에 끝내기 #49)."""
from .data import TOK, STOI, VOCAB, MASK, L, fmt, encode, decode, make, valid, well_formed
from .model import LM
from .train import set_seed, corrupt, ar_loss, mdm_loss, train
from .sample import ar_generate, diffuse, diffuse_blocks

BOS = VOCAB          # AR 모델만 쓰는 시작 토큰 (어휘 + 1)
