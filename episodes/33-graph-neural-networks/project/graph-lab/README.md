# graph-lab · 그래프 신경망 실습

「그래프 신경망 한번에 끝내기」(#33)의 실습입니다. 실습용으로 만든 가상 논문 인용망(논문 1,400편 · 분야 7개 · 단어 300개 · 인용 3,500개, 실제 데이터 아님)으로, 분야를 아는 논문 140편만 가지고 나머지 논문의 분야를 맞히고, 숨긴 인용을 예측합니다. 그래프 신경망은 PyTorch만으로 직접 만들었습니다(GCN · GraphSAGE · GAT · GIN · GAE).

```bash
uv sync --group dev
uv run pytest -q              # 그래프 기본 · 메시지 전달 층 · GCN 학습 · 분자와 이웃 샘플링 (4개)
uv run main.py data           # 가상 인용망 → out/papers.csv · out/citations.csv
uv run main.py train          # GCN(분야 분류) + GAE(인용 예측) → out/models.pt
uv run main.py evaluate       # 분야 정확도: 단어만(MLP) · 연결만(라벨 전파) · 단어 + 연결(GCN)
uv run main.py predict 7      # 논문 7의 분야 예측과 이웃 논문
uv run main.py cite 7         # 논문 7이 인용할 만한 논문 5편
```

| 파일 | 하는 일 |
| --- | --- |
| `citation/data.py` | 가상 논문 인용망(동질성 · 인기 논문 · 잡음 많은 단어)과 가상 분자(니트로기가 있으면 독성) |
| `gnnkit/graph.py` | 인접 행렬 · GCN 정규화 · PageRank · BFS · 라벨 전파 · 랜덤 워크 임베딩 |
| `gnnkit/models.py` | GCNConv · SAGEConv · GATConv · GINConv, 노드 분류 모델 · 그래프 분류기 · GAE |
| `gnnkit/train.py` | 노드 분류 · 이웃 샘플링 미니배치 · 그래프 분류 · 링크 예측 학습과 평가 |
| `main.py` | data · train · evaluate · predict · cite |
| `tests/test_gnnkit.py` | 실습이 깨지지 않았는지 확인하는 테스트 4개 |

GPU가 없어도 CPU로 명령마다 1분 안에 끝납니다.
