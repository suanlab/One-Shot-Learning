"""분류 학습 루프 (#27과 같은 모양): AdamW · 코사인 · 기울기 자르기 · 조기 종료 + 증강."""
import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed=31):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def loaders(splits, batch_size=64):
    return [DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=(i == 0)) for i, (X, y) in enumerate(splits)]


def evaluate(model, loader):
    model.eval(); n = c = 0; tot = 0.0
    with torch.no_grad():
        for x, y in loader:
            out = model(x); tot += nn.functional.cross_entropy(out, y).item() * len(y)
            c += (out.argmax(1) == y).sum().item(); n += len(y)
    return {"loss": tot / n, "acc": c / n}


def fit(model, train_loader, val_loader, *, epochs=15, lr=3e-3, patience=5, augment=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "val": [], "val_acc": []}
    best, state, wait, t0 = 1e9, None, 0, time.perf_counter()
    for ep in range(epochs):
        model.train(); tot = n = 0
        for x, y in train_loader:
            if augment is not None:
                x = augment(x)
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        v = evaluate(model, val_loader)
        hist["train"].append(tot / n); hist["val"].append(v["loss"]); hist["val_acc"].append(v["acc"])
        if v["loss"] < best - 1e-4:
            best, state, wait = v["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    hist["seconds"] = time.perf_counter() - t0
    return hist


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(x).softmax(1)
