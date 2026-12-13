# 강의 노트 검색기 (mini-search)

「#07 자료구조 한번에 끝내기」 실습 프로젝트입니다. #01 ~ #06 강의 노트 380개를 오늘 배운 자료구조로 검색합니다. 파이썬 표준 라이브러리만 씁니다.

| 기능 | 자료구조 | 파일 |
| --- | --- | --- |
| 낱말로 노트 찾기 | 역색인 = 해시 테이블(dict) + 집합(set) | `minisearch.py` · `InvertedIndex` |
| 점수 높은 노트 k개 고르기 | 힙 (`heapq.nlargest`) | `InvertedIndex.search` |
| 앞 글자로 자동완성 | 트라이 + 스택(DFS) | `Trie` |
| 같은 검색은 바로 답하기 | LRU 캐시 = 해시 테이블 + 이중 연결 리스트(`OrderedDict`) | `LRUCache` |

## 실행

```bash
uv run main.py                 # 대화형: 검색어 입력, 「?앞글자」는 자동완성, 빈 줄이면 끝
uv run main.py 포인터 스택      # 한 번만 검색
```

uv가 없으면 `python main.py`로도 됩니다.

## 파일

- `minisearch.py`: 낱말 자르기(`tokenize`) · 역색인 · 트라이 · LRU 캐시 · 검색기(`NoteSearch`)
- `main.py`: 터미널에서 쓰는 검색 화면
- `data/notes.json`: #01 ~ #06 노트북의 설명 셀을 모은 노트 (번호 · 편 · 제목 · 내용)
- `make_notes.py`: `data/notes.json`을 다시 만드는 도구 (저장소 안이면 로컬 노트북, 아니면 GitHub에서 받음)

## 더 해 보기

- `tokenize`의 조사 목록(`JOSA`)을 늘리거나 줄여 검색 결과가 어떻게 바뀌는지 봅니다.
- 점수 계산(`score`)을 바꿔 제목에 나온 낱말에 더 큰 점수를 줍니다.
- 새 편이 나오면 `make_notes.py`의 `EPISODES`에 추가하고 다시 실행합니다.

© SuanLab · [이수안컴퓨터연구소](https://www.youtube.com/@suanlab) · All Rights Reserved

## 테스트

`tests/`의 테스트로 프로젝트가 제대로 동작하는지 확인합니다.

```bash
uv run --with pytest pytest -q
```
