# notes-db: 메모 검색 데이터베이스

「#12 데이터베이스 한번에 끝내기」의 실습 프로젝트입니다. 「한번에 끝내기」 #01 ~ #06의 강의 노트 380개(`data/notes.json`)를 SQLite에 넣고, 세 가지 방법으로 찾습니다.

| 방법 | 어떻게 | 잘하는 것 |
| --- | --- | --- |
| `LIKE '%포인터%'` | 모든 행을 처음부터 훑기 | 단순, 인덱스 없이 |
| FTS5 전문 검색 | trigram 인덱스 + bm25 관련도 | 키워드가 들어간 메모를 빠르게, 관련도 순으로 |
| 벡터 검색 | 글자 2-gram TF-IDF 벡터 + 코사인 유사도 | 표현이 달라도 비슷한 메모 |

실제 서비스는 신경망 임베딩 모델로 벡터를 만들지만, 벡터를 저장하고 가까운 것을 찾는 방법은 같습니다.

## 실행
```bash
uv run main.py build                       # notes.json → notes.db
uv run main.py search "포인터"              # FTS5
uv run main.py search "포인터" --like       # LIKE (비교용)
uv run main.py similar "메모리 주소를 가리키는 변수"
uv run main.py stats
uv run main.py sql "SELECT code, name FROM episodes"
```

## 테이블
| 테이블 | 내용 |
| --- | --- |
| `episodes` | 편 번호 · 이름 |
| `notes` | 메모 (편 번호를 외래 키로) |
| `notes_fts` | FTS5 전문 검색 인덱스 (notes를 따라감) |
| `vectors` | 메모마다 2048차원 float32 벡터 |
| `meta` | 벡터를 만들 때 쓴 IDF |

ⓒ 2027 [SuanLab](https://suanlab.com) · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) | All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
