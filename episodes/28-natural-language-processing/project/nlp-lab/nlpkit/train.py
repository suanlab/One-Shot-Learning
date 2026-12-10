"""학습 루프 (#27 dl-lab과 같은 모양): AdamW · 코사인 스케줄 · 기울기 자르기 · 조기 종료."""
import copy
import time

import torch
from torch import nn
from torch.nn import functional as F


def _step(model, batch, loss_fn):
    *xs, y = batch
    out = model(*xs)
    return loss_fn(out, y), out, y


def evaluate(model, loader, loss_fn=None) -> dict:
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    model.eval()
    tot, n, correct = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            loss, out, y = _step(model, batch, loss_fn)
            tot += loss.item() * len(y); n += len(y)
            if out.ndim == 2:
                correct += (out.argmax(1) == y).sum().item()
    res = {"loss": tot / n}
    if correct:
        res["acc"] = correct / n
    return res


def fit(model, train_loader, val_loader, loss_fn=None, *, epochs=30, lr=3e-3, weight_decay=1e-2, patience=6,
        clip=1.0, verbose=False) -> dict:
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "val": [], "val_acc": []}
    best, best_state, wait, t0 = float("inf"), None, 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for batch in train_loader:
            loss, _, y = _step(model, batch, loss_fn)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        v = evaluate(model, val_loader, loss_fn)
        hist["train"].append(tot / n); hist["val"].append(v["loss"]); hist["val_acc"].append(v.get("acc"))
        if verbose:
            print(f"{ep:2d}  학습 {tot / n:.3f}  검증 {v['loss']:.3f}  {v.get('acc', 0):.1%}")
        if v["loss"] < best - 1e-4:
            best, best_state, wait = v["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(torch.tensor(hist["val"]).argmin())
    hist["seconds"] = time.perf_counter() - t0
    return hist


def lm_loss(logits, y):
    """언어 모델 손실: 모든 자리의 「다음 토큰」 교차 엔트로피 (<pad>는 빼고)"""
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=0)


def predict_proba(model, loader):
    model.eval()
    ps = []
    with torch.no_grad():
        for *xs, _ in loader:
            ps.append(model(*xs).softmax(1)[:, 1])
    return torch.cat(ps)
