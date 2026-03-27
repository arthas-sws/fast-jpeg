from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.fftpack import dct, idct


@dataclass(frozen=True)
class HVNTransformPlan:
    strategy: str
    # Separable order in code path: first horizontal (axis=1), then vertical (axis=0)
    step_directions: tuple[str, str]
    t_h: np.ndarray | None
    t_v: np.ndarray | None
    t_h_diag: np.ndarray | None
    t_v_diag: np.ndarray | None


def _norm_strategy(s: str | None) -> str:
    v = str(s or "A").strip().upper()
    if v not in ("A", "B", "C", "D", "E", "S", "T"):
        v = "A"
    return v


def _load_kernel(path: str) -> np.ndarray:
    p = os.path.normpath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Kernel path not found: {p}")
    t = np.asarray(np.load(p), dtype=np.float64)
    if t.shape != (8, 8):
        raise ValueError(f"Kernel must be (8,8), got {t.shape} from {p}")
    return t


def _diag_flip_kernel(t: np.ndarray) -> np.ndarray:
    # Diagonal-flipped variant: transpose then mirror to map directional basis across axes.
    return np.fliplr(np.flipud(np.asarray(t, dtype=np.float64).T))


def load_hvn_plan_from_env() -> HVNTransformPlan:
    strategy = _norm_strategy(os.environ.get("FASTJPEG_HVN_TRANSFORM_EXPERIMENT", "A"))

    # Keep explicit separable order to avoid implicit step<->direction assumptions.
    # Current implementation applies axis=1 first, then axis=0.
    step_directions = ("horizontal", "vertical")

    t_h = None
    t_v = None
    t_h_diag = None
    t_v_diag = None
    if strategy in ("B", "C", "D", "E"):
        t_h_path = os.environ.get("FASTJPEG_HVN_T_H_PATH", "").strip()
        t_v_path = os.environ.get("FASTJPEG_HVN_T_V_PATH", "").strip()
        if not t_h_path or not t_v_path:
            raise ValueError("FASTJPEG_HVN_T_H_PATH and FASTJPEG_HVN_T_V_PATH are required for strategy B/C/D/E")
        t_h = _load_kernel(t_h_path)
        t_v = _load_kernel(t_v_path)
        t_h_diag = _diag_flip_kernel(t_h)
        t_v_diag = _diag_flip_kernel(t_v)

    return HVNTransformPlan(
        strategy=strategy,
        step_directions=step_directions,
        t_h=t_h,
        t_v=t_v,
        t_h_diag=t_h_diag,
        t_v_diag=t_v_diag,
    )


def step_ops_for_mode(mode: int, plan: HVNTransformPlan) -> tuple[str, str]:
    m = int(mode)
    if m not in (1, 2):
        return ("dct", "dct")

    if plan.strategy == "A":
        return ("dct", "dct")

    if plan.strategy == "B":
        if m == 1:
            return ("kernel_h", "kernel_h")
        return ("kernel_v", "kernel_v")

    if plan.strategy == "D":
        # D: H uses H-kernel on horizontal step; V uses diagonal-flipped H-kernel on vertical step.
        if m == 1:
            return ("kernel_h", "dct")
        return ("dct", "kernel_h_diag")

    if plan.strategy == "E":
        # E: opposite of D using V kernel family.
        if m == 1:
            return ("kernel_v_diag", "dct")
        return ("dct", "kernel_v")

    # strategy C: use directional kernel only on the corresponding transform direction.
    ops: list[str] = []
    for d in plan.step_directions:
        if m == 1 and d == "horizontal":
            ops.append("kernel_h")
        elif m == 2 and d == "vertical":
            ops.append("kernel_v")
        else:
            ops.append("dct")
    return (ops[0], ops[1])


def kernel_step_count(mode: int, plan: HVNTransformPlan) -> tuple[int, int]:
    ops = step_ops_for_mode(mode, plan)
    ks = sum(1 for x in ops if x.startswith("kernel_"))
    return ks, len(ops)


def _forward_1d(block: np.ndarray, *, axis: int, op: str, plan: HVNTransformPlan) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    if op == "dct":
        return dct(b, axis=axis, norm="ortho")
    if op == "kernel_h":
        if plan.t_h is None:
            raise ValueError("kernel_h requested but plan.t_h is None")
        t = plan.t_h
    elif op == "kernel_h_diag":
        if plan.t_h_diag is None:
            raise ValueError("kernel_h_diag requested but plan.t_h_diag is None")
        t = plan.t_h_diag
    elif op == "kernel_v":
        if plan.t_v is None:
            raise ValueError("kernel_v requested but plan.t_v is None")
        t = plan.t_v
    elif op == "kernel_v_diag":
        if plan.t_v_diag is None:
            raise ValueError("kernel_v_diag requested but plan.t_v_diag is None")
        t = plan.t_v_diag
    else:
        raise ValueError(f"Unknown forward op: {op}")

    if axis == 1:
        # For each row r: y[r,:] = T @ x[r,:]
        return np.einsum("ij,rj->ri", t, b, optimize=True)
    # axis == 0: for each col c: y[:,c] = T @ x[:,c]
    return np.einsum("ij,jc->ic", t, b, optimize=True)


def _inverse_1d(block: np.ndarray, *, axis: int, op: str, plan: HVNTransformPlan) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    if op == "dct":
        return idct(b, axis=axis, norm="ortho")
    if op == "kernel_h":
        if plan.t_h is None:
            raise ValueError("kernel_h requested but plan.t_h is None")
        t = plan.t_h
    elif op == "kernel_h_diag":
        if plan.t_h_diag is None:
            raise ValueError("kernel_h_diag requested but plan.t_h_diag is None")
        t = plan.t_h_diag
    elif op == "kernel_v":
        if plan.t_v is None:
            raise ValueError("kernel_v requested but plan.t_v is None")
        t = plan.t_v
    elif op == "kernel_v_diag":
        if plan.t_v_diag is None:
            raise ValueError("kernel_v_diag requested but plan.t_v_diag is None")
        t = plan.t_v_diag
    else:
        raise ValueError(f"Unknown inverse op: {op}")

    inv_t = np.linalg.inv(t)
    if axis == 1:
        # Inverse row-wise: x = inv(T) @ y
        return np.einsum("ij,rj->ri", inv_t, b, optimize=True)
    # Inverse col-wise: x = inv(T) @ y
    return np.einsum("ij,jc->ic", inv_t, b, optimize=True)


def forward_residual_block(residual_centered: np.ndarray, mode: int, plan: HVNTransformPlan) -> np.ndarray:
    cur = np.asarray(residual_centered, dtype=np.float64)
    ops = step_ops_for_mode(mode, plan)
    for step_idx, direction in enumerate(plan.step_directions):
        axis = 1 if direction == "horizontal" else 0
        cur = _forward_1d(cur, axis=axis, op=ops[step_idx], plan=plan)
    return cur


def inverse_residual_block(coeff: np.ndarray, mode: int, plan: HVNTransformPlan) -> np.ndarray:
    cur = np.asarray(coeff, dtype=np.float64)
    ops = step_ops_for_mode(mode, plan)
    for step_idx in (1, 0):
        direction = plan.step_directions[step_idx]
        axis = 1 if direction == "horizontal" else 0
        cur = _inverse_1d(cur, axis=axis, op=ops[step_idx], plan=plan)
    return cur
