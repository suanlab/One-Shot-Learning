"""물체 검출 도구: IoU · NMS · 격자 정답 만들기 · 예측 풀기 · AP."""
import numpy as np
import torch


def iou(a, b) -> float:
    """두 상자 (x1, y1, x2, y2)의 겹친 넓이 / 합친 넓이"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, thr=.4):
    """점수 높은 상자부터 남기고, 그것과 IoU가 thr보다 큰 상자는 지움"""
    order, keep = list(np.argsort(scores)[::-1]), []
    while order:
        i = order.pop(0); keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) <= thr]
    return keep


def grid_targets(objs, S=8, size=64, n_cls=4):
    """물체 목록 → (N, S, S, 5 + 종류) 정답: 중심이 들어간 칸이 그 물체를 맡음"""
    T = torch.zeros(len(objs), S, S, 5 + n_cls)
    cell = size / S
    for n, boxes in enumerate(objs):
        for k, x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            i, j = min(int(cy // cell), S - 1), min(int(cx // cell), S - 1)
            T[n, i, j, 0] = 1
            T[n, i, j, 1:5] = torch.tensor([cx / cell - j, cy / cell - i, (x2 - x1) / size, (y2 - y1) / size])
            T[n, i, j, 5 + k] = 1
    return T


def grid_loss(P, T, w_box=5.0, w_noobj=.5):
    obj = T[..., 0] == 1
    l_obj = torch.nn.functional.binary_cross_entropy_with_logits(P[..., 0], T[..., 0], reduction="none")
    l_obj = (l_obj * torch.where(obj, 1.0, w_noobj)).mean()
    if obj.any():
        pb = torch.cat([P[..., 1:3].sigmoid(), P[..., 3:5].sigmoid()], -1)[obj]
        l_box = ((pb[:, :2] - T[..., 1:3][obj]) ** 2).sum(1).mean() + ((pb[:, 2:].sqrt() - T[..., 3:5][obj].sqrt()) ** 2).sum(1).mean()
        l_cls = torch.nn.functional.cross_entropy(P[..., 5:][obj], T[..., 5:][obj].argmax(1))
    else:
        l_box = l_cls = torch.tensor(0.0)
    return l_obj + w_box * l_box + l_cls


def decode(P, size=64, conf=.5, nms_thr=.4):
    """예측 (S, S, 5 + 종류) → [(종류, 점수, x1, y1, x2, y2)]"""
    S = P.shape[0]; cell = size / S
    obj = P[..., 0].sigmoid(); out = []
    for i in range(S):
        for j in range(S):
            p = obj[i, j].item()
            cls_p = P[i, j, 5:].softmax(0)
            k = int(cls_p.argmax()); s = p * cls_p[k].item()
            if s < conf:
                continue
            cx, cy = (j + P[i, j, 1].sigmoid().item()) * cell, (i + P[i, j, 2].sigmoid().item()) * cell
            w, h = P[i, j, 3].sigmoid().item() * size, P[i, j, 4].sigmoid().item() * size
            out.append((k, s, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    if not out:
        return []
    keep = nms([o[2:] for o in out], [o[1] for o in out], nms_thr)
    return [out[k] for k in keep]


def average_precision(preds, gts, n_cls=4, thr=.5):
    """종류마다 정밀도-재현율 곡선 아래 넓이(AP), 그 평균이 mAP"""
    aps = []
    for c in range(n_cls):
        dets = [(s, n, b) for n, ps in enumerate(preds) for k, s, *b in ps if k == c]
        dets.sort(key=lambda d: -d[0])
        gt = {n: [g[1:] for g in gs if g[0] == c] for n, gs in enumerate(gts)}
        used = {n: [False] * len(v) for n, v in gt.items()}
        n_gt = sum(len(v) for v in gt.values())
        tp = []
        for s, n, b in dets:
            ious = [iou(b, g) for g in gt[n]]
            m = int(np.argmax(ious)) if ious else -1
            if m >= 0 and ious[m] >= thr and not used[n][m]:
                used[n][m] = True; tp.append(1)
            else:
                tp.append(0)
        tp = np.array(tp); ctp = np.cumsum(tp); prec = ctp / (np.arange(len(tp)) + 1); rec = ctp / max(n_gt, 1)
        mrec = np.r_[0, rec, 1]; mpre = np.r_[1, prec, 0]
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]        # 오른쪽에서 본 최대 정밀도 (곡선을 계단으로)
        aps.append(float(np.sum(np.diff(mrec) * mpre[1:])))
    return aps
