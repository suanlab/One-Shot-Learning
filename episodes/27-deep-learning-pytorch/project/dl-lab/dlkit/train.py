"""학습 루프 하나로 분류 · 회귀를 모두: 순전파 → 손실 → 역전파 → 갱신, 검증 손실로 조기 종료."""
import copy
import time

import torch
from torch import nn


def _step(model, batch, loss_fn):
    *xs, y = batch
    out = model(*xs)
    return loss_fn(out, y), out, y


def evaluate(model, loader, loss_fn) -> dict:
    """평가 모드에서 손실 평균과 (분류면) 정확도"""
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


def fit(model, train_loader, val_loader, loss_fn, *, epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-4,
        patience: int = 15, scheduler: str | None = "cosine", verbose: bool = False) -> dict:
    """AdamW로 학습하고, 검증 손실이 patience번 연속 좋아지지 않으면 멈춘 뒤 가장 좋았던 가중치로 되돌림"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if scheduler == "cosine" else None
    hist = {"train": [], "val": [], "val_acc": [], "lr": []}
    best, best_state, wait, t0 = float("inf"), None, 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for batch in train_loader:
            loss, _, y = _step(model, batch, loss_fn)
            opt.zero_grad()                      # ① 기울기 비우기
            loss.backward()                      # ② 역전파: 모든 파라미터의 기울기 계산
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()                           # ③ 갱신
            tot += loss.item() * len(y); n += len(y)
        v = evaluate(model, val_loader, loss_fn)
        hist["train"].append(tot / n); hist["val"].append(v["loss"]); hist["val_acc"].append(v.get("acc"))
        hist["lr"].append(opt.param_groups[0]["lr"])
        if sched:
            sched.step()
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  학습 {tot / n:.4f}  검증 {v['loss']:.4f}")
        if v["loss"] < best - 1e-5:
            best, best_state, wait = v["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(torch.tensor(hist["val"]).argmin())
    hist["seconds"] = time.perf_counter() - t0
    return hist


def predict_cars(model, loader):
    """log 가격 예측을 만 원 단위로 되돌림"""
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x_num, x_cat, y in loader:
            ps.append(model(x_num, x_cat)); ys.append(y)
    return torch.expm1(torch.cat(ps)), torch.expm1(torch.cat(ys))


def regression_report(pred, true) -> dict:
    err = pred - true
    return {"MAE": err.abs().mean().item(), "RMSE": err.pow(2).mean().sqrt().item(),
            "R2": 1 - err.pow(2).sum().item() / (true - true.mean()).pow(2).sum().item(),
            "MAPE": (err.abs() / true).mean().item()}
