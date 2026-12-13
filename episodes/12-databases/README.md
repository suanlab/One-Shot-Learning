# #12 데이터베이스 한번에 끝내기

> 2단계 · 컴퓨터 과학 핵심 · 한번에 끝내기 · One-Shot Learning 2027

- 영상: (공개 후 링크)
- 노트북: [notebook.ipynb](notebook.ipynb) · [Colab에서 열기](https://colab.research.google.com/github/suanlab/One-Shot-Learning/blob/main/episodes/12-databases/notebook.ipynb)
- 슬라이드: [slides/](slides/)
- 실습 프로젝트: [project/notes-db/](project/notes-db/) (`uv run main.py build`)

## 이 강의에서 만들 것
SQLite로 테이블을 만들고 SELECT · WHERE · GROUP BY · JOIN · 서브쿼리를 써 보고, 정규화와 제약 조건으로 설계하고, 100만 행에서 인덱스(B+ 트리)의 효과를 재고, 트랜잭션으로 계좌 이체를 안전하게 만듭니다. NoSQL(JSON 문서)과 벡터 검색 · RAG, SQL 인젝션 · pandas · ORM도 다룹니다. 실습에서는 강의 노트 380개를 담은 메모 검색 데이터베이스를 만들어 LIKE · FTS5 전문 검색 · 벡터 검색을 비교합니다.

## 학습 목표
1. 데이터베이스와 DBMS가 파일보다 나은 점을 설명한다.
2. SQL로 테이블을 만들고, 조회 · 집계 · JOIN을 한다.
3. 정규화로 테이블을 설계하고, 키와 제약 조건을 건다.
4. 인덱스(B+ 트리)가 조회를 빠르게 하는 원리와 대가를 설명한다.
5. 트랜잭션과 ACID를 이해하고, 실패해도 데이터가 망가지지 않게 쓴다.
6. NoSQL과 벡터 데이터베이스가 언제 필요한지 말하고, 벡터 검색을 직접 한다.

## 선수 지식
#03 파이썬(dict · list), #07 자료구조(해시 테이블 · 트리), #11 네트워크(서버와 API). SQL이나 데이터베이스 서버 설치는 몰라도 됩니다.

## 챕터
| 챕터 | 영상 시간 |
| --- | --- |
| 오프닝: 데이터는 어디에 저장될까 | |
| 데이터베이스란 | |
| 테이블과 SQL | |
| 집계와 JOIN | |
| 데이터베이스 설계 | |
| 인덱스 | |
| 트랜잭션 | |
| NoSQL | |
| 벡터 데이터베이스 | |
| 파이썬에서 데이터베이스 쓰기 | |
| 실습: 메모 검색 데이터베이스 | |
| 정리 | |

## 다음 편
#13 소프트웨어 공학 한번에 끝내기
