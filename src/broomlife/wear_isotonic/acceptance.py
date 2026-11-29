"""轻量曲线的独立回放验收。

压缩曲线必须与原曲线在同一段独立回放单据上给出可接受结果：单笔磨耗
预测偏差不超过容差，且没有任何刷盘的换盘判断发生变化。验收不通过时
保留原版试算，在线推理继续使用原曲线。
"""

from dataclasses import dataclass

from ..settings import WEAR_THRESHOLD, WEAR_TOLERANCE
from .estimator import load
from .light import crosses, predict
from .service import score


@dataclass(frozen=True)
class CurveAcceptance:
    accepted: bool
    cases: int
    tolerance: float
    max_error: float | None
    over_tolerance: tuple[str, ...]
    switched: tuple[str, ...]
    monotone: bool
    reason: str


def _steps(curve):
    return [value for _, value in curve]


def is_monotone(curve) -> bool:
    values = _steps(curve)
    return all(right >= left for left, right in zip(values, values[1:]))


def accept_curve(replay, model, curve) -> CurveAcceptance:
    """在独立回放单据上比较轻量曲线与原曲线，决定是否采用轻量版本。"""
    curve = curve or ()
    if not curve:
        return CurveAcceptance(
            False, len(replay), WEAR_TOLERANCE, None, (), (), False, "NO_LIGHT_CURVE"
        )
    monotone = is_monotone(curve)
    errors = []
    over = []
    flips = []
    for signal in replay:
        original = score(model, signal)
        light = predict(curve, load(signal))
        error = abs(light - original)
        errors.append(error)
        if error > WEAR_TOLERANCE:
            over.append(signal.record.case_id)
        if crosses(original) != crosses(light):
            flips.append(signal.record.case_id)
    peak = max(errors) if errors else None
    accepted = bool(curve) and monotone and peak is not None and peak <= WEAR_TOLERANCE
    accepted = accepted and not over and not flips
    if not monotone:
        reason = "CURVE_NOT_MONOTONE"
    elif peak is None:
        reason = "NO_REPLAY_CASES"
    elif over or flips:
        reason = "REPLAY_MISMATCH"
    else:
        reason = "ACCEPTED"
    return CurveAcceptance(
        accepted,
        len(replay),
        WEAR_TOLERANCE,
        peak,
        tuple(over),
        tuple(flips),
        monotone,
        reason,
    )


def card(acceptance: CurveAcceptance, curve) -> dict:
    return {
        "accepted": acceptance.accepted,
        "reason": acceptance.reason,
        "replay_cases": acceptance.cases,
        "tolerance_mm": acceptance.tolerance,
        "max_error_mm": acceptance.max_error,
        "over_tolerance": list(acceptance.over_tolerance),
        "switched": list(acceptance.switched),
        "monotone": acceptance.monotone,
        "threshold_mm": WEAR_THRESHOLD,
        "points": [{"load": x, "wear_mm": y} for x, y in curve],
    }
