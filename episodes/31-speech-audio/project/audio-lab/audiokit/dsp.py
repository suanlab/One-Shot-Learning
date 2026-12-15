"""신호 처리: STFT · Mel 필터뱅크 · 로그 Mel · MFCC · Griffin-Lim · WAV 입출력 (NumPy · SciPy만 사용)."""
import io

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import stft as _stft, istft as _istft

N_FFT, HOP, N_MELS = 512, 160, 64          # 16 kHz에서 창 32 ms · 보폭 10 ms


def to_db(p, floor=1e-10):
    return 10 * np.log10(np.maximum(p, floor))


def stft(x, n_fft=N_FFT, hop=HOP, sr=16000):
    f, t, Z = _stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="even", padded=True)
    return f, t, Z * n_fft / 2


def istft(Z, n_fft=N_FFT, hop=HOP, sr=16000):
    return _istft(Z / (n_fft / 2), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)[1]


def hz_to_mel(f):
    return 2595 * np.log10(1 + np.asarray(f) / 700)


def mel_to_hz(m):
    return 700 * (10 ** (np.asarray(m) / 2595) - 1)


def mel_filterbank(sr=16000, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=None):
    """삼각 필터 n_mels개: Mel 척도에서 같은 간격 (낮은 주파수는 촘촘, 높은 주파수는 듬성)."""
    fmax = fmax or sr / 2
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo + 1e-9), (hi - bins) / (hi - c + 1e-9)), 0, None)
    return fb


_FB = {}


def log_mel(x, sr=16000, n_mels=N_MELS):
    """소리 → 로그 Mel spectrogram (Mel 개수, 프레임 수), dB."""
    key = (sr, n_mels)
    if key not in _FB:
        _FB[key] = mel_filterbank(sr, N_FFT, n_mels)
    _, _, Z = stft(x, sr=sr)
    return to_db(_FB[key] @ (np.abs(Z) ** 2)).astype(np.float32)


def mfcc(x, n=13, sr=16000):
    """로그 Mel에 DCT → 앞쪽 n개 계수 (스펙트럼 포락선의 요약)."""
    return dct(log_mel(x, sr), type=2, axis=0, norm="ortho")[:n]


def mel_to_linear(mel_db, sr=16000, n_fft=N_FFT):
    """로그 Mel(dB) → 선형 크기 스펙트럼 (필터뱅크의 의사 역행렬, 음수는 0으로)."""
    fb = mel_filterbank(sr, n_fft, mel_db.shape[0])
    p = np.linalg.pinv(fb) @ (10 ** (mel_db / 10))
    return np.sqrt(np.maximum(p, 0))


def griffin_lim(mag, n_iter=60, seed=0):
    """크기만 있는 spectrogram에서 위상을 되풀이해 추정하고 소리로 되돌림."""
    rng = np.random.default_rng(seed)
    ang = np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(n_iter):
        y = istft(mag * ang)
        _, _, Z = stft(y)
        Z = Z[:, :mag.shape[1]]
        if Z.shape[1] < mag.shape[1]:
            Z = np.pad(Z, ((0, 0), (0, mag.shape[1] - Z.shape[1])))
        ang = np.exp(1j * np.angle(Z))
    return istft(mag * ang).astype(np.float32)


def wav_bytes(x, sr=16000):
    buf = io.BytesIO()
    wavfile.write(buf, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def write_wav(path, x, sr=16000):
    with open(path, "wb") as f:
        f.write(wav_bytes(x, sr))


def read_wav(path):
    sr, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x / 32768.0
    if x.ndim > 1:
        x = x.mean(1)
    return sr, x.astype(np.float32)
