"""연습 서점 「수안책방」의 책 데이터 (모두 지어낸 것).

같은 seed로 만들어서 언제 실행해도 같은 책 48권이 나옵니다.
day를 바꾸면 일부 책의 값 · 재고가 바뀝니다 (책값 모니터 실습용).
"""
import random
from datetime import date, timedelta

CATEGORIES = ["프로그래밍", "데이터", "인공지능", "디자인"]
PUBLISHERS = ["수안출판", "새벽책방", "가람북스", "별빛미디어"]
AUTHORS = ["김하늘", "이도윤", "박서연", "최민준", "정하린", "강지호", "윤서아", "장예준", "임채원", "한지우", "오세린", "서준혁"]
WORDS = {
    "프로그래밍": ["파이썬", "자바스크립트", "러스트", "알고리즘", "깃", "리눅스", "웹 서버", "테스트"],
    "데이터": ["SQL", "pandas", "데이터 정제", "시각화", "통계", "엑셀 자동화", "데이터 수집", "대시보드"],
    "인공지능": ["머신러닝", "딥러닝", "LLM", "에이전트", "추천 시스템", "컴퓨터 비전", "강화학습", "프롬프트"],
    "디자인": ["UX", "타이포그래피", "색", "인포그래픽", "피그마", "아이콘", "레이아웃", "브랜딩"],
}
FORMS = ["{w} 첫걸음", "실전 {w}", "{w}의 모든 것", "하루 한 시간 {w}", "그림으로 보는 {w}", "{w} 쿡북"]

N_BOOKS = 48
PER_PAGE = 12


def _books() -> list[dict]:
    rng = random.Random(2024)
    out = []
    for i in range(1, N_BOOKS + 1):
        cat = CATEGORIES[(i - 1) % 4]
        w = WORDS[cat][(i - 1) // 4 % 8]
        title = FORMS[(i * 7) % len(FORMS)].format(w=w)
        out.append(dict(
            id=i, title=title, author=AUTHORS[rng.randrange(len(AUTHORS))], category=cat,
            publisher=PUBLISHERS[rng.randrange(4)], base_price=rng.choice([15, 18, 22, 25, 28, 32, 36]) * 1000,
            rating=rng.choice([3, 4, 4, 5, 5, 2]), pages=rng.randrange(180, 620, 4),
            published=(date(2025, 1, 1) + timedelta(days=rng.randrange(700))).isoformat(),
            isbn=f"979-11-{rng.randrange(1000, 9999)}-{rng.randrange(100, 999)}-{i % 10}",
            base_stock=rng.choice([0, 3, 7, 12, 20, 35]),
        ))
    return out


BOOKS = _books()


def snapshot(day: int = 0) -> list[dict]:
    """그날의 책 값 · 재고. day 0이 기준이고, 하루가 지날 때마다 몇 권이 할인 · 인상 · 품절됩니다."""
    out = []
    for b in BOOKS:
        price, stock = b["base_price"], b["base_stock"]
        for d in range(1, day + 1):
            r = random.Random(d * 97 + b["id"])
            roll = r.random()
            if roll < 0.10:
                price = int(price * 0.9 // 100 * 100)          # 10% 할인
            elif roll < 0.14:
                price = int(price * 1.1 // 100 * 100)          # 10% 인상
            if r.random() < 0.08:
                stock = 0 if stock else 10                      # 품절 ↔ 다시 들어옴
        out.append({**b, "price": price, "stock": stock})
    return out
