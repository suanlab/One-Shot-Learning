"""효과음 만들기: 소리를 숫자로 직접 합성해 assets/*.ogg로 저장합니다.

브라우저용(pygbag)은 WAV를 받지 않으므로, 웹에서도 나오는 OGG로 저장합니다 (soundfile 사용).
"""
import math
import random
from pathlib import Path

import soundfile as sf

RATE = 22050  # 1초에 22050번 소리의 높이를 적습니다


def save(name, samples):
    """-1.0 ~ 1.0 사이의 숫자 목록을 OGG 파일로 저장합니다."""
    Path("assets").mkdir(exist_ok=True)
    sf.write(f"assets/{name}.ogg", [max(-1, min(1, s)) for s in samples], RATE, format="OGG", subtype="VORBIS")


def laser(sec=0.18):
    """높은 음에서 낮은 음으로 미끄러지는 네모파: 「뿅」"""
    out, phase = [], 0.0
    for i in range(int(RATE * sec)):
        t = i / RATE
        phase += (1400 - 5000 * t) / RATE
        out.append((0.4 if phase % 1 < 0.5 else -0.4) * (1 - t / sec))
    return out


def boom(sec=0.5):
    """점점 작아지는 잡음: 「쾅」"""
    random.seed(5)
    out, v = [], 0.0
    for i in range(int(RATE * sec)):
        v = v * 0.8 + random.uniform(-1, 1) * 0.2          # 잡음을 부드럽게 해서 낮은 소리로
        out.append(v * 2.5 * (1 - i / (RATE * sec)) ** 2)
    return out


def coin(sec=0.25):
    """두 음이 이어지는 사인파: 「띠링」(아이템)"""
    return [0.5 * math.sin(2 * math.pi * (988 if i < RATE * 0.08 else 1319) * i / RATE) * (1 - i / (RATE * sec))
            for i in range(int(RATE * sec))]


if __name__ == "__main__":
    save("laser", laser())
    save("boom", boom())
    save("coin", coin())
    print("assets/laser.ogg · boom.ogg · coin.ogg 를 만들었습니다")
