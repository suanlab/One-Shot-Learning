"""가상 소리 데이터 (실제 녹음 아님): 소리 6종류, 그리고 모음을 이어 붙인 「가상 음성」.

모음은 성대 펄스(음원)를 formant 공명(필터)에 통과시키는 원천-필터 모델로 만듭니다.
"""
import numpy as np
from scipy.signal import lfilter, butter

SR = 16000
CLASSES = ["휘파람", "사이렌", "북", "박수", "화음", "새소리"]
# 한국어 모음의 대략적인 formant (F1, F2, F3, Hz)
VOWELS = {"아": (750, 1250, 2600), "이": (300, 2250, 3000), "우": (340, 780, 2400),
          "에": (480, 1900, 2600), "오": (470, 880, 2550)}


def _env(n, attack=.01, release=.05, sr=SR):
    e = np.ones(n)
    a, r = max(1, int(attack * sr)), max(1, int(release * sr))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _place(out, x, start):
    end = min(len(out), start + len(x))
    if end > start:
        out[start:end] += x[:end - start]


def _whistle(rng, n, t):
    f = rng.uniform(900, 2400) * (1 + .03 * np.sin(2 * np.pi * rng.uniform(4, 7) * t)) * np.linspace(1, rng.uniform(.8, 1.25), n)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, .05, .15)


def _siren(rng, n, t):
    lo, hi, per = rng.uniform(500, 800), rng.uniform(1100, 1600), rng.uniform(.35, .8)
    f = lo + (hi - lo) * (.5 - .5 * np.cos(2 * np.pi * t / per + rng.uniform(0, 6.3)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(ph) + .4 * np.sin(2 * ph) + .2 * np.sin(3 * ph)) * _env(n) * .6


def _drum(rng, n, t):
    out = np.zeros(n)
    for s in rng.uniform(0, .8, rng.integers(2, 5)):
        m = int(.35 * SR); tt = np.arange(m) / SR
        f0 = rng.uniform(60, 140)
        hit = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 1.5 * np.exp(-tt * 30))) / SR) * np.exp(-tt * rng.uniform(8, 14))
        hit[:80] += rng.normal(0, .4, 80) * np.linspace(1, 0, 80)
        _place(out, hit, int(s * SR))
    return out


def _clap(rng, n, t):
    out = np.zeros(n)
    b, a = butter(2, [1000 / (SR / 2), 4500 / (SR / 2)], "band")
    for s in np.sort(rng.uniform(0, .9, rng.integers(2, 7))):
        m = int(.08 * SR)
        burst = lfilter(b, a, rng.normal(0, 1, m)) * np.exp(-np.arange(m) / SR * rng.uniform(40, 70))
        _place(out, burst * 2.5, int(s * SR))
    return out


def _chord(rng, n, t):
    root = 220 * 2 ** (rng.integers(-5, 7) / 12)
    steps = (0, 4, 7) if rng.random() < .5 else (0, 3, 7)
    out = np.zeros(n)
    for st in steps:
        f = root * 2 ** (st / 12)
        for h in range(1, 6):
            out += np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6.3)) / h ** 1.3
    return out * np.exp(-t * rng.uniform(1.5, 3.5)) * _env(n, .005, .05) * .35


def _bird(rng, n, t):
    out = np.zeros(n)
    for s in np.sort(rng.uniform(0, .9, rng.integers(3, 9))):
        m = int(rng.uniform(.04, .1) * SR); tt = np.arange(m) / SR
        f = np.linspace(rng.uniform(2000, 4500), rng.uniform(2500, 6500), m)
        chirp = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * np.arange(m) / m) ** 2
        _place(out, chirp, int(s * SR))
    return out


_MAKERS = [_whistle, _siren, _drum, _clap, _chord, _bird]


def make_sound(kind, rng=None, dur=1.0, snr_db=None):
    """소리 하나 (1초 · 16 kHz): 무작위 높이 · 길이 · 위치 + 배경 잡음."""
    rng = rng if rng is not None else np.random.default_rng()
    n = int(dur * SR); t = np.arange(n) / SR
    x = _MAKERS[CLASSES.index(kind) if isinstance(kind, str) else kind](rng, n, t)
    x = x / (np.abs(x).max() + 1e-9)
    if rng.random() < .5:                                                 # 다른 소리가 작게 섞임 (헷갈리게)
        other = _MAKERS[int(rng.integers(0, len(_MAKERS)))](rng, n, t)
        x = x + rng.uniform(.3, .7) * other / (np.abs(other).max() + 1e-9)
    snr = rng.uniform(-12, 8) if snr_db is None else snr_db
    noise = rng.normal(0, 1, n)
    noise = lfilter([1], [1, -rng.uniform(0, .95)], noise)              # 색이 다른 배경 잡음
    noise *= np.sqrt(np.mean(x ** 2) / np.mean(noise ** 2) / 10 ** (snr / 10))
    y = (x + noise) * rng.uniform(.3, .9)
    return (y / max(1, np.abs(y).max())).astype(np.float32)


def make_sounds(n, seed=31, dur=1.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(CLASSES), n)
    X = np.stack([make_sound(int(k), rng, dur) for k in y])
    return X, y


def synth_vowel(v, dur=.25, f0=120.0, rng=None, scale=1.0):
    """원천-필터 모델: 성대 펄스열(음높이 f0) → formant 공명 3개."""
    rng = rng if rng is not None else np.random.default_rng()
    n = int(dur * SR)
    f0s = f0 * (1 + .02 * np.sin(2 * np.pi * 5 * np.arange(n) / SR)) * (1 + rng.normal(0, .003, n))
    phase = np.cumsum(f0s / SR)
    src = np.diff(np.floor(phase), prepend=0.0)                            # 주기마다 펄스 1개
    src = lfilter([1], [1, -.95], src) + rng.normal(0, .02, n)             # 부드러운 성대 파형 + 숨소리
    y = src
    for f, bw in zip(np.array(VOWELS[v]) * scale, (80, 110, 160)):
        r = np.exp(-np.pi * bw / SR); th = 2 * np.pi * f / SR
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    return y / (np.abs(y).max() + 1e-9) * _env(n, .02, .04)


def make_utterance(seq, rng=None, f0=None, scale=None, noise=None):
    """모음 열 → 소리와, 10 ms 단위 프레임마다의 정답 (0 = 쉼, 1 ~ 5 = 모음)."""
    rng = rng if rng is not None else np.random.default_rng()
    f0 = rng.uniform(95, 230) if f0 is None else f0
    scale = rng.uniform(.88, 1.15) if scale is None else scale
    names = list(VOWELS)
    parts, frames = [np.zeros(int(rng.uniform(.05, .15) * SR))], []
    frames += [0] * (len(parts[0]) // 160)
    for i, v in enumerate(seq):
        dur = rng.uniform(.09, .22)
        x = synth_vowel(v, dur, f0 * rng.uniform(.95, 1.05), rng, scale * rng.uniform(.95, 1.05)) * rng.uniform(.5, 1)
        gap = np.zeros(int(rng.uniform(0, .06) * SR))
        parts += [x, gap]
        frames += [names.index(v) + 1] * (len(x) // 160) + [0] * (len(gap) // 160)
    y = np.concatenate(parts)
    y = y / np.abs(y).max() + rng.normal(0, rng.uniform(.03, .3) if noise is None else noise, len(y))     # 잡음 크기도 제각각
    return (y / np.abs(y).max() * .8).astype(np.float32), np.array(frames)


def make_speech(n, seed=31, min_len=2, max_len=5, return_f0=False, noise=None):
    """가상 음성 n개: (소리 목록, 모음 문자열 목록, 프레임 정답 목록[, 음높이 목록])."""
    rng = np.random.default_rng(seed)
    names = list(VOWELS)
    waves, texts, frames, f0s = [], [], [], []
    for _ in range(n):
        seq = [names[k] for k in rng.integers(0, len(names), rng.integers(min_len, max_len + 1))]
        f0 = rng.uniform(95, 230)
        w, f = make_utterance(seq, rng, f0=f0, noise=noise)
        waves.append(w); texts.append("".join(seq)); frames.append(f); f0s.append(f0)
    return (waves, texts, frames, f0s) if return_f0 else (waves, texts, frames)
