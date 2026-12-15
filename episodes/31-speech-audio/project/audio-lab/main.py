"""audio-lab: 가상 소리 분류 · 모음 받아쓰기(CTC) · 모음 말하기(작은 TTS).

    uv run main.py sample                      # 소리 6종류 예시 WAV → out/samples/
    uv run main.py train                       # 로그 Mel CNN 소리 분류기 학습 → out/cnn.pt
    uv run main.py predict out/samples/0.wav   # WAV 파일 판정
    uv run main.py asr                         # 모음 받아쓰기(CTC) 학습 → 글자 오류율 · out/ctc.pt
    uv run main.py say 아이우에오               # 작은 TTS + Griffin-Lim → out/say.wav
"""
import sys
from pathlib import Path

import numpy as np
import torch

import audiokit as ak
import sounds

OUT = Path(__file__).parent / "out"


def _norm_stats(M):
    return float(M.mean()), float(M.std())


def sample(n=8):
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    X, y = sounds.make_sounds(n, seed=7)
    for i, x in enumerate(X):
        ak.write_wav(OUT / "samples" / f"{i}.wav", x)
    print(f"{n}개 → {OUT / 'samples'} (정답: {', '.join(sounds.CLASSES[k] for k in y)})")
    return y


def train(n=3000, epochs=12):
    OUT.mkdir(exist_ok=True)
    X, y = sounds.make_sounds(n)
    M = np.stack([ak.log_mel(x) for x in X])
    ntr, nva = int(n * .6), int(n * .2)
    mu, sd = _norm_stats(M[:ntr])
    Mt, yt = torch.tensor((M - mu) / sd)[:, None], torch.tensor(y)
    L = ak.loaders([(Mt[:ntr], yt[:ntr]), (Mt[ntr:ntr + nva], yt[ntr:ntr + nva]), (Mt[ntr + nva:], yt[ntr + nva:])])
    ak.set_seed(31)
    m = ak.AudioCNN(ch=(8, 16, 32))
    h = ak.fit(m, L[0], L[1], epochs=epochs)
    acc = ak.evaluate(m, L[2])["acc"]
    torch.save({"state": m.state_dict(), "mu": mu, "sd": sd}, OUT / "cnn.pt")
    print(f"학습 {len(h['val'])}번 · {h['seconds']:.0f}초 · 파라미터 {ak.count_params(m):,}개 · 평가 정확도 {acc:.1%} → {OUT / 'cnn.pt'}")
    return acc


def predict(*paths):
    ck = torch.load(OUT / "cnn.pt", weights_only=False)
    m = ak.AudioCNN(ch=(8, 16, 32)); m.load_state_dict(ck["state"])
    res = []
    for p in paths:
        _, x = ak.read_wav(p)
        x = np.pad(x[:16000], (0, max(0, 16000 - len(x))))
        z = torch.tensor((ak.log_mel(x) - ck["mu"]) / ck["sd"])[None, None]
        pr = ak.predict(m, z)[0]
        k = int(pr.argmax()); res.append((sounds.CLASSES[k], float(pr[k])))
        print(f"{Path(p).name}: {sounds.CLASSES[k]} {pr[k]:.0%}")
    return res


def asr(n=1300, epochs=15):
    OUT.mkdir(exist_ok=True)
    W, T, _ = sounds.make_speech(n)
    feats = [ak.log_mel(w) for w in W]
    ntr = int(n * .77)
    mu, sd = _norm_stats(np.concatenate([f.ravel() for f in feats[:ntr]]))
    feats = [((f - mu) / sd).astype(np.float32) for f in feats]
    ak.set_seed(31)
    m = ak.CTCModel(hidden=64)
    h = ak.fit_ctc(m, feats[:ntr], T[:ntr], epochs=epochs)
    hyp = ak.transcribe(m, feats[ntr:])
    c = ak.cer(T[ntr:], hyp)
    torch.save({"state": m.state_dict(), "mu": mu, "sd": sd}, OUT / "ctc.pt")
    print(f"학습 {h['seconds']:.0f}초 · 평가 {len(hyp)}개 글자 오류율 {c:.1%} · 예: {T[ntr]} → {hyp[0]} → {OUT / 'ctc.pt'}")
    return c


def say(text="아이우에오", f0=140, epochs=15):
    OUT.mkdir(exist_ok=True)
    W, T, Fr, F0 = sounds.make_speech(800, seed=5, return_f0=True, noise=.005)
    mels = [ak.log_mel(w) for w in W]
    mu, sd = float(np.mean([m.mean() for m in mels])), float(np.mean([m.std() for m in mels]))
    toks = [torch.tensor(np.pad(f[:m.shape[1]], (0, max(0, m.shape[1] - len(f))), mode="edge")) for f, m in zip(Fr, mels)]
    ys = [torch.tensor((m - mu) / sd) for m in mels]
    ak.set_seed(31)
    tts = ak.TinyTTS()
    opt = torch.optim.AdamW(tts.parameters(), 2e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(ys)).split(32):
            Tm = max(ys[i].shape[1] for i in idx)
            tk = torch.stack([torch.nn.functional.pad(toks[i], (0, Tm - len(toks[i]))) for i in idx])
            yb = torch.stack([torch.nn.functional.pad(ys[i], (0, Tm - ys[i].shape[1])) for i in idx])
            f = torch.tensor([F0[i] for i in idx], dtype=torch.float32)[:, None].expand(-1, Tm) / 200
            loss = (tts(tk, f) - yb).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    names = list(sounds.VOWELS)
    fr = [0] * 8
    for ch in text:
        fr += [names.index(ch) + 1] * 18 + [0] * 4
    fr += [0] * 8
    with torch.no_grad():
        m = tts.eval()(torch.tensor(fr)[None], torch.full((1, len(fr)), f0 / 200))[0].numpy() * sd + mu
    w = ak.griffin_lim(ak.mel_to_linear(m))
    w = w / np.abs(w).max() * .8
    ak.write_wav(OUT / "say.wav", w)
    print(f"「{text}」 {len(w) / 16000:.2f}초 → {OUT / 'say.wav'}")
    return w


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["train"]
    {"sample": sample, "train": train, "predict": predict, "asr": asr, "say": say}[cmd](*args)
