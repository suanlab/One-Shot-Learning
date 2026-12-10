"""회귀용 학습 루프 (#27 dl-lab과 같은 모양): AdamW · 코사인 스케줄 · 기울기 자르기 · 조기 종료."""
import copy
import time

import torch
from torch import nn


def evaluate(model, loader, loss_fn=None) -> float:
    loss_fn = loss_fn or nn.MSELoss()
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            tot += loss_fn(model(x), y).item() * len(y); n += len(y)
    return tot / n


def fit(model, train_loader, val_loader, loss_fn=None, *, epochs=20, lr=2e-3, weight_decay=1e-4, patience=5,
        clip=1.0, verbose=False) -> dict:
    loss_fn = loss_fn or nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "val": []}
    best, best_state, wait, t0 = float("inf"), None, 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        v = evaluate(model, val_loader, loss_fn)
        hist["train"].append(tot / n); hist["val"].append(v)
        if verbose:
            print(f"{ep:2d}  학습 {tot / n:.4f}  검증 {v:.4f}")
        if v < best - 1e-5:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(torch.tensor(hist["val"]).argmin())
    hist["seconds"] = time.perf_counter() - t0
    return hist


def predict(model, x, batch_size=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])
