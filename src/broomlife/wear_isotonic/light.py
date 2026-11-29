"""轻量磨耗曲线：至多十二个点的单调折线。

压缩只读取训练得到的池相邻违例单调回归状态，不使用回放段或待裁决段的
记录。门槛附近的点单独保留，避免换盘判断在当前班次被折线插值带偏。
"""

from bisect import bisect_left, bisect_right
from math import isfinite

from ..settings import LIGHT_CURVE_LIMIT, WEAR_THRESHOLD
from .estimator import infer_load


def crosses(value: float, threshold: float = WEAR_THRESHOLD) -> bool:
    """预测刚好压线仍算未过门槛，只有严格高于门槛才进入换盘队列。"""
    return value > threshold


def predict(curve, loading: float) -> float:
    """按折线读取轻量曲线，两端保持水平外推。"""
    if not curve:
        raise ValueError("轻量曲线没有可用曲线点")
    pivots = [point[0] for point in curve]
    index = bisect_left(pivots, loading)
    if index == 0:
        return max(0.0, curve[0][1])
    if index == len(curve):
        return max(0.0, curve[-1][1])
    left, right = curve[index - 1], curve[index]
    width = right[0] - left[0]
    if width <= 0:
        return max(0.0, right[1])
    weight = (loading - left[0]) / width
    estimate = left[1] * (1 - weight) + right[1] * weight
    return max(0.0, estimate) if isfinite(estimate) else max(0.0, right[1])


def _crossing_load(pivots, values, threshold):
    """训练曲线上首次严格越过门槛的负载；曲线始终不过门槛时返回 None。"""
    for index in range(1, len(pivots)):
        left, right = values[index - 1], values[index]
        if left <= threshold < right:
            return pivots[index - 1] + (threshold - left) * (
                pivots[index] - pivots[index - 1]
            ) / (right - left)
    return None


def _sampled_curve(state):
    """从训练状态逐段取样，用确定性网格约束折线的最大偏差。"""
    pivots = tuple(state["anchors"])
    values = [pool[2] for pool in state["pools"]]
    grid = set(pivots)
    for index in range(1, len(pivots)):
        left, right = pivots[index - 1], pivots[index]
        for step in range(1, 8):
            grid.add(left + (right - left) * step / 8)
    ordered = sorted(grid)
    return ordered, [infer_load(state, point) for point in ordered]


def _monotone(values):
    running = values[0]
    result = [running]
    for value in values[1:]:
        running = max(running, value)
        result.append(running)
    return result


def _segment_errors(points, values, grid, sampled):
    """候选点两两之间的线性插值最大偏差。"""
    size = len(points)
    errors = [[0.0] * size for _ in range(size)]
    for i in range(size - 1):
        for j in range(i + 1, size):
            left, right = points[i], points[j]
            width = right - left
            if width <= 0:
                continue
            low, high = bisect_left(grid, left), bisect_right(grid, right)
            worst = 0.0
            for position in range(low, high):
                weight = (grid[position] - left) / width
                line = values[i] * (1 - weight) + values[j] * weight
                deviation = abs(line - sampled[position])
                if deviation > worst:
                    worst = deviation
            errors[i][j] = worst
    return errors


def _walk(errors, start, end, limit, size):
    best = [[float("inf")] * size for _ in range(limit + 1)]
    back = [[-1] * size for _ in range(limit + 1)]
    best[1][start] = 0.0
    for count in range(2, limit + 1):
        for end_index in range(start + 1, end + 1):
            chosen, previous = float("inf"), -1
            for start_index in range(start, end_index):
                if best[count - 1][start_index] == float("inf"):
                    continue
                value = max(best[count - 1][start_index], errors[start_index][end_index])
                if value < chosen:
                    chosen, previous = value, start_index
            best[count][end_index] = chosen
            back[count][end_index] = previous
    return best, back


def _reconstruct(back, end, count, stop):
    selected = []
    index = end
    while index != stop:
        selected.append(index)
        index = back[count][index]
        count -= 1
    selected.append(stop)
    return selected


def compress(state, limit: int = LIGHT_CURVE_LIMIT, threshold: float = WEAR_THRESHOLD):
    """把训练曲线压缩为不超过 ``limit`` 个单调曲线点。"""
    if type(limit) is not int or limit < 2:
        raise ValueError("轻量曲线至少保留两个端点")
    pivots = tuple(state["anchors"])
    values = [pool[2] for pool in state["pools"]]
    if len(pivots) <= limit:
        return tuple(zip(pivots, values))

    grid, sampled = _sampled_curve(state)
    crossing = _crossing_load(pivots, values, threshold)
    candidates = set(pivots)
    candidates.update(
        (pivots[index - 1] + pivots[index]) / 2 for index in range(1, len(pivots))
    )
    if crossing is not None:
        candidates.add(crossing)
    points = sorted(candidates)
    sampled = _monotone(sampled)
    curve_values = _monotone([infer_load(state, point) for point in points])
    size = len(points)
    errors = _segment_errors(points, curve_values, grid, sampled)

    forced = (
        bisect_left(points, crossing)
        if crossing is not None and crossing in candidates
        else None
    )
    if forced is None:
        best, back = _walk(errors, 0, size - 1, limit, size)
        chosen, count = min(
            (best[count][size - 1], count) for count in range(2, limit + 1)
        )
        selected = _reconstruct(back, size - 1, count, 0)
    else:
        left_best, left_back = _walk(errors, 0, forced, limit, size)
        right_best, right_back = _walk(errors, forced, size - 1, limit, size)
        chosen, pair = float("inf"), None
        for left_count in range(1, limit + 1):
            if left_best[left_count][forced] == float("inf"):
                continue
            for right_count in range(1, limit + 2 - left_count):
                if right_best[right_count][size - 1] == float("inf"):
                    continue
                value = max(
                    left_best[left_count][forced],
                    right_best[right_count][size - 1],
                )
                if value < chosen:
                    chosen, pair = value, (left_count, right_count)
        left_count, right_count = pair
        selected = _reconstruct(left_back, forced, left_count, 0)
        selected += _reconstruct(right_back, size - 1, right_count, forced)
        selected = sorted(set(selected))

    return tuple((points[index], curve_values[index]) for index in selected)
