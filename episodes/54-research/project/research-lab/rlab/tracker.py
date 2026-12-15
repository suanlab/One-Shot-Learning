"""작은 실험 기록기: 설정 · seed · 환경 · 결과를 한 줄 JSON으로 남기고, 설정 해시로 같은 실험을 찾음."""
import hashlib
import json
import platform
import time
from pathlib import Path

import torch


def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


def log(path, cfg, result):
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), hash=config_hash(cfg), config=cfg, result=result,
               env=dict(python=platform.python_version(), torch=torch.__version__, threads=torch.get_num_threads()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load(path):
    p = Path(path); return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
