"""nlp-lab: 가상 영화 리뷰 감성 분석과 미니 GPT

  uv run main.py compare            TF-IDF + 로지스틱 회귀 · GRU · 트랜스포머를 같은 평가 데이터로 비교
  uv run main.py train              양방향 GRU 감성 분류기 학습 → out/sentiment.pt
  uv run main.py predict "배우 연기는 좋았지만 결말이 지루했다"
  uv run main.py gpt                글자 단위 미니 GPT 학습 → out/gpt.pt, 새 리뷰 쓰기
"""
import argparse
import sys
import warnings
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

import nlpkit as K

OUT = Path(__file__).parent / "out"
torch.set_num_threads(2)
warnings.filterwarnings("ignore")


def tfidf_baseline(tr, te, ngram=(1, 2)):
    v = TfidfVectorizer(token_pattern=r"[가-힣A-Za-z0-9]+", ngram_range=ngram)
    lr = LogisticRegression(C=10, max_iter=2000).fit(v.fit_transform(tr.clean), tr.label)
    return lr.predict_proba(v.transform(te.clean))[:, 1]


def train_sentiment(tr, va, te, kind="gru"):
    bpe = K.BPE.train(tr.clean, 400)
    voc = K.Vocab([bpe(t) for t in tr.clean])
    K.set_seed(28)
    loaders = K.text_loaders((tr, va, te), bpe, voc)
    model = K.RNNClassifier(len(voc), kind=kind) if kind != "transformer" else K.TransformerClassifier(len(voc))
    lr = 1e-3 if kind == "transformer" else 3e-3
    hist = K.fit(model, loaders[0], loaders[1], epochs=30, lr=lr)
    return model, bpe, voc, loaders, hist


def compare():
    tr, va, te = K.review_splits()
    rows = [("TF-IDF(단어) + 로지스틱", tfidf_baseline(tr, te, (1, 1))), ("TF-IDF(단어 1 ~ 2개) + 로지스틱", tfidf_baseline(tr, te))]
    for kind in ["gru", "transformer"]:
        m, _, _, L, _ = train_sentiment(tr, va, te, kind)
        rows.append(({"gru": "양방향 GRU", "transformer": "트랜스포머 인코더"}[kind], K.predict_proba(m, L[2]).numpy()))
    print(f"{'모델':<28}{'정확도':>8}{'대조 문장':>10}")
    for name, p in rows:
        ok = (p > .5) == te.label.values
        print(f"{name:<28}{ok.mean():>8.1%}{ok[te.kind.values == '대조'].mean():>10.1%}")


def train():
    tr, va, te = K.review_splits()
    m, bpe, voc, L, hist = train_sentiment(tr, va, te)
    res = K.evaluate(m, L[2])
    OUT.mkdir(exist_ok=True)
    torch.save({"state": m.state_dict(), "merges": bpe.merges, "itos": voc.itos}, OUT / "sentiment.pt")
    print(f"학습 {len(hist['val'])}번 · 평가 정확도 {res['acc']:.1%} → {OUT / 'sentiment.pt'}")


def predict(texts):
    ck = torch.load(OUT / "sentiment.pt", weights_only=False)
    bpe = K.BPE(ck["merges"])
    voc = K.Vocab([]); voc.itos = ck["itos"]; voc.stoi = {t: i for i, t in enumerate(voc.itos)}
    m = K.RNNClassifier(len(voc), kind="gru"); m.load_state_dict(ck["state"]); m.eval()
    ids, lens = K.pad_batch([voc.encode(bpe(K.normalize(t))) for t in texts])
    with torch.no_grad():
        p = m(ids, lens).softmax(1)[:, 1]
    return p.tolist()


def gpt(n_samples=5):
    tr, va, _ = K.review_splits()
    cv = K.Vocab([K.chars(t) for t in tr.clean])
    enc = lambda df: K.pad_batch([cv.encode(K.chars(t), bos=True, eos=True) for t in df.clean], 48)[0]  # noqa: E731
    a, b = enc(tr), enc(va)
    L = DataLoader(TensorDataset(a[:, :-1], a[:, 1:]), batch_size=64, shuffle=True)
    V = DataLoader(TensorDataset(b[:, :-1], b[:, 1:]), batch_size=256)
    K.set_seed(28)
    g = K.MiniGPT(len(cv), max_len=47)
    K.fit(g, L, V, K.lm_loss, epochs=10, lr=3e-3, patience=3)
    OUT.mkdir(exist_ok=True)
    torch.save({"state": g.state_dict(), "itos": cv.itos}, OUT / "gpt.pt")
    out = g.generate(torch.full((n_samples, 1), K.BOS), 46, temperature=.8, top_k=10, eos=K.EOS)
    for o in out.tolist():
        o = o[1:]
        o = o[:o.index(K.EOS)] if K.EOS in o else o
        print("·", "".join(cv.decode(o)).replace("▁", " "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compare", "train", "predict", "gpt"])
    ap.add_argument("text", nargs="*")
    a = ap.parse_args()
    if a.cmd == "compare":
        compare()
    elif a.cmd == "train":
        train()
    elif a.cmd == "predict":
        texts = a.text or ["배우 연기는 좋았지만 결말이 지루했다"]
        for t, p in zip(texts, predict(texts)):
            print(f"{'긍정' if p > .5 else '부정'} {max(p, 1 - p):.0%}  {t}")
    else:
        gpt()
    sys.exit(0)
