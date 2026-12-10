import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audiokit as ak  # noqa: E402
import sounds  # noqa: E402


def test_sounds_and_features():
    X, y = sounds.make_sounds(12, seed=0)
    assert X.shape == (12, 16000) and np.abs(X).max() <= 1
    M = ak.log_mel(X[0])
    assert M.shape == (64, 101)
    assert ak.mfcc(X[0]).shape == (13, 101)
    fb = ak.mel_filterbank()
    assert fb.shape == (64, 257) and (fb.sum(1) > 0).all()


def test_fft_finds_tone():
    t = np.arange(16000) / 16000
    x = np.sin(2 * np.pi * 440 * t)
    f = np.fft.rfftfreq(16000, 1 / 16000)[np.abs(np.fft.rfft(x)).argmax()]
    assert abs(f - 440) < 1
    _, _, Z = ak.stft(x)
    y = ak.istft(Z)[:16000]
    assert np.abs(y - x).max() < 1e-3                     # STFT → 역변환이 원래대로


def test_ctc_tools():
    logp = torch.full((7, 6), -10.0)
    for t, k in enumerate([0, 1, 1, 0, 1, 2, 2]):
        logp[t, k] = 0
    assert ak.greedy_decode(logp) == "아아이"            # 빈칸이 같은 글자 두 번을 나눔
    assert ak.cer(["아이우"], ["아우"]) == 1 / 3
    w, frames = sounds.make_utterance(list("아이"), np.random.default_rng(0))
    assert set(frames) >= {0, 1, 2}


def test_cnn_learns():
    X, y = sounds.make_sounds(600, seed=3)
    M = np.stack([ak.log_mel(x) for x in X])
    Mt = torch.tensor((M - M.mean()) / M.std())[:, None]
    L = ak.loaders([(Mt[:450], torch.tensor(y[:450])), (Mt[450:], torch.tensor(y[450:]))])
    ak.set_seed(0)
    m = ak.AudioCNN(ch=(8, 16, 32))
    ak.fit(m, L[0], L[1], epochs=6)
    assert ak.evaluate(m, L[1])["acc"] > .5
