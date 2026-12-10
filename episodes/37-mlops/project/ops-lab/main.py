"""ops-lab: 가상 통신사 고객 이탈 예측 모델을 기록 · 탐색 · 등록 · 서빙 · 감시 (MLflow · Optuna, 모두 로컬).

    uv run main.py data               # 열두 달 데이터 요약: 달마다 해지율 · 평균 요금
    uv run main.py train              # 1 ~ 3월로 기본 모델 학습 → MLflow 기록 · 레지스트리 등록 (첫 모델이면 champion)
    uv run main.py tune 30            # Optuna TPE 30번 → 가장 좋은 설정으로 학습 · 등록 (도전자)
    uv run main.py promote            # 챔피언 vs 최신 도전자: 4월 성능 + 행동 시험을 통과하면 교체
    uv run main.py predict            # champion으로 요청 3건 예측 (잘못된 요청은 거절)
    uv run main.py monitor 10         # 11월(10) 데이터의 드리프트(PSI)와 성능(AUC)
"""
import json
import sys
from pathlib import Path

from churn import make_history, data_hash, FEATURES
from opskit import model as M, drift as Dr, serve as Sv, checks as Ck, tracking as T

OUT = Path(__file__).parent / "out"
NAME = "churn-model"
TRAIN, HOLD = [0, 1, 2], 3


def _hist():
    return make_history()


def data():
    d = _hist()
    s = d.groupby("month").agg(고객=("churn", "size"), 해지율=("churn", "mean"), 평균요금=("fee", "mean"), 상담전화=("calls", "mean"))
    s.index = [f"{m + 1}월" for m in s.index]
    print(s.round(3).to_string())
    print(f"데이터 지문(전체): {data_hash(d)}")
    return s


def _log_and_register(mdl, params, tr, tag):
    d = _hist()
    ev = M.evaluate(mdl, d[d.month == HOLD])
    tests = Ck.behavior_tests(mdl, d[d.month == HOLD])
    tags = {"data_hash": data_hash(tr), "train_months": ",".join(str(m + 1) for m in TRAIN), "role": tag,
            "behavior_ok": str(all(v >= need for _, v, need in tests))}
    run_id, info = T.log_run(tag, params, {f"hold_{k}": v for k, v in ev.items()}, tags, model=mdl, register=NAME)
    version = info.registered_model_version
    return version, ev, tags


def train():
    T.setup(OUT)
    d = _hist(); tr = d[d.month.isin(TRAIN)]
    params = {**M.DEFAULT}
    mdl = M.fit(tr, params)
    version, ev, tags = _log_and_register(mdl, params, tr, "baseline")
    client = T.MlflowClient()
    if not client.get_registered_model(NAME).aliases:
        T.set_alias(NAME, "champion", version)
    print(f"기본 모델 → {NAME} 버전 {version} · 4월 AUC {ev['auc']:.3f} · 데이터 지문 {tags['data_hash']}")
    return version


def tune(n_trials=30):
    from opskit import tune as Tu
    T.setup(OUT)
    d = _hist(); tr = d[d.month.isin(TRAIN[:-1])]; va = d[d.month == TRAIN[-1]]
    study, sec = Tu.run_study(tr, va, "tpe", int(n_trials), prune=True)
    pruned = sum(t.state.name == "PRUNED" for t in study.trials)
    params = {**M.DEFAULT, **study.best_params, "max_iter": study.best_trial.user_attrs.get("trees", 200)}
    full = d[d.month.isin(TRAIN)]
    mdl = M.fit(full, params)
    version, ev, _ = _log_and_register(mdl, params, full, "tuned")
    print(f"Optuna TPE {int(n_trials)}번 · {sec:.0f}초 · 가지치기 {pruned}번 · 검증 AUC {study.best_value:.3f}")
    print(f"도전자 → {NAME} 버전 {version} · 4월 AUC {ev['auc']:.3f} · 설정 {json.dumps({k: round(v, 4) for k, v in study.best_params.items()})}")
    return version


def promote(min_gain=0.002):
    client = T.setup(OUT)
    champ_v = client.get_registered_model(NAME).aliases["champion"]
    latest = max(int(v.version) for v in client.search_model_versions(f"name='{NAME}'"))
    if int(champ_v) == latest:
        print(f"도전자가 없습니다 (챔피언 = 최신 버전 {latest})"); return champ_v
    d = _hist(); hold = d[d.month == HOLD]
    champ, chall = T.load(NAME, "champion"), T.mlflow.sklearn.load_model(f"models:/{NAME}/{latest}")
    a, b = M.evaluate(champ, hold)["auc"], M.evaluate(chall, hold)["auc"]
    ok = all(v >= need for _, v, need in Ck.behavior_tests(chall, hold))
    win = b >= a + float(min_gain) and ok
    if win: T.set_alias(NAME, "champion", latest)
    print(f"챔피언 버전 {champ_v} AUC {a:.4f} vs 도전자 버전 {latest} AUC {b:.4f} · 행동 시험 {'통과' if ok else '실패'}"
          f" → {'교체' if win else '유지'} (기준: {float(min_gain):+.3f} 이상)")
    return latest if win else champ_v


def predict():
    T.setup(OUT)
    client = T.MlflowClient()
    v = client.get_registered_model(NAME).aliases["champion"]
    svc = Sv.Predictor(T.load(NAME, "champion"), version=v)
    ok = [{"age": 35, "tenure": 3, "fee": 89.0, "calls": 4, "usage": 30.0, "contract": 0, "app": 0},
          {"age": 52, "tenure": 60, "fee": 45.0, "calls": 0, "usage": 8.0, "contract": 1, "app": 1}]
    bad = [{"age": 35, "tenure": 3, "fee": "많음", "calls": 4, "usage": 30.0, "contract": 0}]
    for req in (ok, bad):
        print(json.dumps(svc.predict(req), ensure_ascii=False))
    return svc


def monitor(month=10):
    month = int(month)
    T.setup(OUT)
    d = _hist(); ref, cur = d[d.month.isin(TRAIN)], d[d.month == month]
    rep = Dr.report(ref, cur, FEATURES)
    ev = M.evaluate(T.load(NAME, "champion"), cur)
    print(f"{month + 1}월 vs 학습(1 ~ 3월) 데이터")
    print(rep.to_string(index=False, formatters={"KS p값": "{:.1e}".format}))
    print(f"champion 성능: AUC {ev['auc']:.3f} · 예측 해지율 {ev['pred_rate']:.1%} vs 실제 {ev['true_rate']:.1%}")
    return rep, ev


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["data"]
    {"data": data, "train": train, "tune": tune, "promote": promote, "predict": predict, "monitor": monitor}[cmd](*args)
