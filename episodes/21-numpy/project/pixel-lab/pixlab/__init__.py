"""pixel-lab: 사진을 NumPy 배열로 다루는 이미지 편집기.

사진 = (높이, 너비, 3) 모양의 배열. 값은 0.0 ~ 1.0 (float32), 마지막 축은 빨강 · 초록 · 파랑.
"""
from . import adjust, color, filters, geometry, io  # noqa: F401
