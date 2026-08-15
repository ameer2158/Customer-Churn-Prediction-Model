from __future__ import annotations

from typing import Any, Iterator

C_VALUES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
L1_RATIOS = [0.25, 0.5, 0.75]
CLASS_WEIGHTS: list[Any] = [
    None,
    "balanced",
    {0: 1.0, 1: 1.5},
    {0: 1.0, 1: 2.0},
    {0: 1.0, 1: 2.5},
    {0: 1.0, 1: 3.0},
]
SCALE_MODES = ("all", "continuous")


def _compatible(penalty: str, solver: str, l1_ratio: float | None) -> bool:
    if penalty == "elasticnet":
        return solver == "saga" and l1_ratio is not None
    if penalty == "l1":
        return solver in {"liblinear", "saga"} and l1_ratio is None
    if penalty == "l2":
        return solver in {"liblinear", "saga", "lbfgs"} and l1_ratio is None
    return False


def iter_valid_combinations() -> Iterator[dict[str, Any]]:
    for scale_mode in SCALE_MODES:
        for class_weight in CLASS_WEIGHTS:
            for C in C_VALUES:
                for penalty, solvers, ratios in (
                    ("l1", ("liblinear", "saga"), (None,)),
                    ("l2", ("liblinear", "saga", "lbfgs"), (None,)),
                    ("elasticnet", ("saga",), L1_RATIOS),
                ):
                    for solver in solvers:
                        for l1_ratio in ratios:
                            if not _compatible(penalty, solver, l1_ratio):
                                continue
                            params = {
                                "scale__scale_mode": scale_mode,
                                "clf__penalty": penalty,
                                "clf__C": C,
                                "clf__solver": solver,
                                "clf__class_weight": class_weight,
                            }
                            if l1_ratio is not None:
                                params["clf__l1_ratio"] = l1_ratio
                            yield params


def build_parameter_grid() -> list[dict[str, Any]]:
    return list(iter_valid_combinations())


def count_search_space() -> dict[str, int]:
    grid = build_parameter_grid()
    return {
        "total_valid_candidates": len(grid),
        "scale_modes": len(SCALE_MODES),
        "C_values": len(C_VALUES),
        "class_weight_options": len(CLASS_WEIGHTS),
    }


def is_valid_combination(params: dict[str, Any]) -> bool:
    penalty = params.get("clf__penalty") or params.get("penalty")
    solver = params.get("clf__solver") or params.get("solver")
    l1_ratio = params.get("clf__l1_ratio", params.get("l1_ratio"))
    return _compatible(penalty, solver, l1_ratio)
