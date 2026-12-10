"""pkit: 프롬프트 실험용 작은 GPT (prompt-lab 실습용)."""
from .chars import Chars
from .model import GPT
from .generate import generate, pick
from .train import set_seed, batchify, train
from .prompting import answer, final, correct, vote, allowed_ids, accuracy
