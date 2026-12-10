"""MLflow를 내 컴퓨터 안에서만: SQLite 파일 하나에 실험 · 모델 레지스트리를 기록 (서버 · 외부 전송 없음)."""
import contextlib
import io
import logging
import os
import warnings
from pathlib import Path

# 원격 사용 통계 전송 · 안내 문구 끄기 (기록은 모두 로컬 파일에만)
os.environ.update(MLFLOW_DISABLE_TELEMETRY="true", DO_NOT_TRACK="true", MLFLOW_DISABLE_AGENT_HINT="1")
import mlflow                                   # noqa: E402
from mlflow.tracking import MlflowClient        # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="mlflow")

# HistGradientBoosting 모델을 불러올 때 믿어도 되는 타입 (내가 저장한 파일일 때만!)
TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def setup(root, experiment="churn"):
    """root/mlflow.db 에 기록하도록 설정 → MlflowClient."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{root.resolve() / 'mlflow.db'}")
    client = MlflowClient()
    if client.get_experiment_by_name(experiment) is None:                 # 모델 파일도 root/artifacts 아래에
        client.create_experiment(experiment, artifact_location=(root.resolve() / "artifacts").as_uri())
    mlflow.set_experiment(experiment)
    return client


def log_run(name, params, metrics, tags=None, model=None, register=None):
    """실험 한 번 = 설정 · 결과 · 꼬리표 (+ 모델 파일). register에 이름을 주면 레지스트리에 새 버전으로 등록."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if tags: mlflow.set_tags(tags)
        if model is not None:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):   # 등록 안내 문구 숨김
                info = mlflow.sklearn.log_model(model, name="model", skops_trusted_types=TRUSTED,
                                                pip_requirements=["scikit-learn", "pandas", "numpy"],
                                                registered_model_name=register)
            return run.info.run_id, info
    return run.info.run_id, None


def set_alias(name, alias, version):
    MlflowClient().set_registered_model_alias(name, alias, str(version))


def load(name, alias="champion"):
    return mlflow.sklearn.load_model(f"models:/{name}@{alias}")
