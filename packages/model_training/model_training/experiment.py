from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from model_training.comparison import build_comparison_reports
from model_training.config import TrainingPlatformConfig
from model_training.datasets import load_training_datasets, split_xy
from model_training.inference_contract import build_inference_contract
from model_training.registry import build_global_registry
from model_training.trainers import create_trainer
from model_training.utils import hardware_info, load_model_config, write_json
from model_training.validation import verify_feature_engineering_artifacts


def _plot_roc(y_true, y_proba, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_pr(y_true, y_proba, path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR AUC={pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_calibration(y_true, y_proba, path: Path, title: str) -> None:
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="uniform")
    plt.figure(figsize=(6, 5))
    plt.plot(prob_pred, prob_true, marker="o")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_confusion(cm, path: Path, title: str) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, int(val), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def generate_model_plots(trainer, algorithm: str, plots_dir: Path) -> None:
    model_plot_dir = plots_dir / algorithm
    model_plot_dir.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        frame = trainer.datasets.validation if split == "validation" else trainer.datasets.test
        x, y = split_xy(frame, trainer.datasets.feature_names, trainer.datasets.target_column)
        proba = trainer.predict_proba(x)
        pred = trainer.predict(x)
        from sklearn.metrics import confusion_matrix

        _plot_roc(y, proba, model_plot_dir / f"roc_{split}.png", f"{algorithm} ROC ({split})")
        _plot_pr(y, proba, model_plot_dir / f"pr_{split}.png", f"{algorithm} PR ({split})")
        _plot_calibration(y, proba, model_plot_dir / f"calibration_{split}.png", f"{algorithm} calibration ({split})")
        _plot_confusion(
            confusion_matrix(y, pred),
            model_plot_dir / f"confusion_{split}.png",
            f"{algorithm} confusion ({split})",
        )


def plot_metric_comparison(rows: list[dict[str, Any]], path: Path) -> None:
    algorithms = [r["algorithm"] for r in rows]
    pr_vals = [r["validation_metrics"]["pr_auc"] for r in rows]
    plt.figure(figsize=(8, 5))
    plt.bar(algorithms, pr_vals, color="#4C72B0")
    plt.ylabel("Validation PR-AUC")
    plt.title("Model comparison")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


class TrainingExperimentV1:
    def __init__(self, config: TrainingPlatformConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        cfg = self.config
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        cfg.experiments_dir.mkdir(parents=True, exist_ok=True)
        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        cfg.plots_dir.mkdir(parents=True, exist_ok=True)

        fe_checksums = verify_feature_engineering_artifacts(cfg)
        datasets = load_training_datasets(cfg)
        experiment_dir = cfg.experiments_dir / "experiment_001"
        experiment_dir.mkdir(parents=True, exist_ok=True)

        results: list[dict[str, Any]] = []
        trainers = {}

        for name in cfg.model_configs:
            model_cfg = load_model_config(cfg.configs_dir / f"{name}.yaml")
            trainer = create_trainer(name, cfg, model_cfg, datasets)
            trainer.prepare()
            trainer.train()
            trainers[name] = trainer

            x_val, _ = split_xy(datasets.validation, datasets.feature_names, datasets.target_column)
            start = time.perf_counter()
            _ = trainer.predict_proba(x_val)
            latency_ms = (time.perf_counter() - start) / len(x_val) * 1000

            model_dir = cfg.models_dir / name
            trainer.save(model_dir)
            val_metrics = trainer.evaluate("validation")
            test_metrics = trainer.evaluate("test")
            generate_model_plots(trainer, name, cfg.plots_dir)

            inference = build_inference_contract(
                datasets.feature_names,
                datasets.target_column,
                name,
                cfg.platform_version,
            )
            write_json(model_dir / "inference_contract.json", inference)

            result = {
                "algorithm": name,
                "display_name": model_cfg.get("display_name", name),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "training_seconds": trainer.metadata()["training_seconds"],
                "prediction_latency_ms": latency_ms,
                "artifact_dir": str(model_dir),
                "feature_set_version": cfg.feature_set_version,
                "preprocessing_version": cfg.preprocessing_version,
                "dataset_checksums": fe_checksums,
            }
            results.append(result)

        best = max(results, key=lambda r: r["validation_metrics"]["pr_auc"])["algorithm"]
        plot_metric_comparison(results, cfg.plots_dir / "metric_comparison.png")
        build_comparison_reports(cfg, results, best)
        registry = build_global_registry(cfg, results, best)

        experiment_payload = {
            "experiment_id": "experiment_001",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": cfg.random_state,
            "feature_set_version": cfg.feature_set_version,
            "preprocessing_version": cfg.preprocessing_version,
            "dataset_checksums": fe_checksums,
            "selected_model": best,
            "hardware": hardware_info(),
            "models": results,
        }
        write_json(experiment_dir / "experiment.json", experiment_payload)

        return {"best_model": best, "registry": registry, "experiment": experiment_payload}
