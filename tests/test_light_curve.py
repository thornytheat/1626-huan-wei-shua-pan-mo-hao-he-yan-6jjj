import pytest

from broomlife.brush_usage.contracts import Observation
from broomlife.settings import WEAR_THRESHOLD
from broomlife.sweep_duty.contracts import Signal
from broomlife.wear_isotonic.acceptance import accept_curve, is_monotone
from broomlife.wear_isotonic.contracts import Fit
from broomlife.wear_isotonic.estimator import load
from broomlife.wear_isotonic.light import compress, crosses, predict
from broomlife.wear_isotonic.service import score


def state_of(values, *, start=0.0, step=1.0):
    anchors = tuple(start + step * index for index in range(len(values)))
    pools = tuple(
        (anchor, anchor, value, 3) for anchor, value in zip(anchors, values)
    )
    return {"anchors": anchors, "pools": pools, "label_mass": sum(values)}


def model_of(state, curve=None):
    return Fit(state, 40, 0.0, {}, (), (), curve)


def signal_at(load, *, case_id="CASE", day=120):
    record = Observation(case_id, "广场软刷", day, day, 1, 10, {})
    return Signal(record, (load, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (), "全域")


def rising(count):
    return [1.0 * index for index in range(count)]


def test_light_curve_keeps_at_most_twelve_monotone_points():
    state = state_of(rising(40))
    curve = compress(state)
    assert len(curve) <= 12
    assert is_monotone(curve)
    values = [value for _, value in curve]
    assert values[0] == state["pools"][0][2]
    assert values[-1] == state["pools"][-1][2]
    assert curve[0][0] == state["anchors"][0]
    assert curve[-1][0] == state["anchors"][-1]


def test_short_curve_is_returned_untouched():
    state = state_of([2.0, 4.0, 7.0])
    assert compress(state) == tuple(zip(state["anchors"], (2.0, 4.0, 7.0)))


def test_compressed_curve_does_not_drop_below_increasing_load():
    state = state_of([3.0, 9.0, 9.0, 14.0, 21.0, 26.0] * 7)
    curve = compress(state)
    values = [value for _, value in curve]
    assert values == sorted(values)
    probes = [point[0] for point in curve]
    assert [predict(curve, x) for x in probes] == sorted(predict(curve, x) for x in probes)
    assert all(predict(curve, x) <= predict(curve, y) for x, y in zip(probes, probes[1:]))


def test_curve_points_come_only_from_training_state():
    state = state_of(rising(30))
    first = compress(state)
    # 同样的训练状态无论重放段如何都得到同一条曲线。
    assert compress(state) == first
    assert all(
        point[0] in {anchor for anchor in state["anchors"]}
        or any(
            left <= point[0] <= right
            for left, right in zip(state["anchors"], state["anchors"][1:])
        )
        for point in first
    )


def test_threshold_point_survives_compression_when_curve_crosses():
    values = [index * 10.0 / 40 for index in range(41)]
    values = [0.0] * 12 + [index * (WEAR_THRESHOLD + 2) / 28 for index in range(29)]
    state = state_of(values)
    curve = compress(state)
    assert len(curve) <= 12
    assert any(point[1] > WEAR_THRESHOLD for point in curve)
    assert any(point[1] <= WEAR_THRESHOLD for point in curve)
    below = max(x for x, y in curve if y <= WEAR_THRESHOLD)
    above = min(x for x, y in curve if y > WEAR_THRESHOLD)
    original, original_values = state["anchors"], [p[2] for p in state["pools"]]
    crossing = next(
        original[i - 1]
        + (WEAR_THRESHOLD - original_values[i - 1])
        * (original[i] - original[i - 1])
        / (original_values[i] - original_values[i - 1])
        for i in range(1, len(original))
        if original_values[i - 1] <= WEAR_THRESHOLD < original_values[i]
    )
    assert below <= crossing <= above


def test_estimate_exactly_on_threshold_is_not_due():
    assert not crosses(WEAR_THRESHOLD)
    assert crosses(WEAR_THRESHOLD + 1e-9)


def test_predict_flattens_outside_curve_domain():
    curve = ((0.0, 1.0), (1.0, 5.0))
    assert predict(curve, -3.0) == 1.0
    assert predict(curve, 3.0) == 5.0
    assert predict(curve, 0.5) == 3.0


def test_identical_curve_passes_independent_replay():
    state = state_of(rising(10))
    curve = compress(state)
    replay = [signal_at(value) for value in (0.0, 3.5, 6.25, 9.0)]
    result = accept_curve(replay, model_of(state), curve)
    assert result.accepted and result.reason == "ACCEPTED"
    assert result.max_error == 0.0 and result.cases == len(replay)


def test_any_forecast_beyond_tolerance_fails_replay():
    state = state_of(rising(10))
    curve = ((0.0, 0.0), (5.0, 4.5), (10.0, 10.0))
    replay = [signal_at(5.0, case_id="BIG"), signal_at(1.0, case_id="FINE")]
    result = accept_curve(replay, model_of(state), curve)
    assert not result.accepted and result.reason == "REPLAY_MISMATCH"
    assert result.over_tolerance == ("BIG",)
    assert result.max_error == 0.5


def test_changed_switch_decision_fails_even_within_tolerance():
    state = state_of([float(index) for index in range(11)])
    curve = ((0.0, 0.0), (9.0, 9.0), (9.6, 9.35))
    result = accept_curve([signal_at(9.6, case_id="EDGE")], model_of(state), curve)
    assert score(model_of(state), signal_at(9.6)) > WEAR_THRESHOLD
    assert predict(curve, 9.6) <= WEAR_THRESHOLD
    assert abs(predict(curve, 9.6) - score(model_of(state), signal_at(9.6))) < 0.3
    assert not result.accepted
    assert result.switched == ("EDGE",)
    assert not result.over_tolerance


def test_non_monotone_curve_is_rejected():
    curve = ((0.0, 0.0), (5.0, 6.0), (10.0, 5.0))
    result = accept_curve([signal_at(5.0)], model_of(state_of(rising(10))), curve)
    assert not result.accepted and result.reason == "CURVE_NOT_MONOTONE"


def test_missing_curve_is_rejected_without_guessing():
    result = accept_curve([signal_at(1.0)], model_of(state_of(rising(10))), None)
    assert not result.accepted and result.reason == "NO_LIGHT_CURVE"


def test_online_score_uses_only_the_accepted_curve():
    state = state_of(rising(10))
    curve = ((0.0, 0.0), (10.0, 10.0))
    row = signal_at(4.0)
    assert score(model_of(state, curve), row) == predict(curve, load(row))
    assert score(model_of(state), row) == 4.0


def test_sample_shift_falls_back_to_original_curve(report):
    # 验收失败整班沿用原曲线，分派证据不指向轻量版本。
    card = report.body["model"]
    assert card["forecast_basis"] == "original_curve"
    assert card["curve"]["accepted"] is False
    assert card["curve"]["reason"] == "REPLAY_MISMATCH"
    assert card["curve"]["max_error_mm"] > card["curve"]["tolerance_mm"]
    assert card["curve"]["switched"] == []
    assert len(card["curve"]["points"]) <= 12


def test_accepted_curve_is_the_one_used_for_online_inference(monkeypatch):
    from broomlife.engine import ROOT, plan
    from broomlife.brush_usage.service import sample
    from broomlife.wear_isotonic import acceptance

    def forced(replay, model, curve):
        return acceptance.CurveAcceptance(
            True, len(replay), 0.3, 0.0, (), (), True, "ACCEPTED"
        )

    original = plan(sample(ROOT)).body
    monkeypatch.setattr("broomlife.engine.accept_curve", forced)
    adopted = plan(sample(ROOT)).body
    assert adopted["model"]["forecast_basis"] == "light_curve"
    assert adopted["model"]["curve"]["accepted"] is True
    points = adopted["model"]["curve"]["points"]
    assert len(points) <= 12
    curve = tuple((row["load"], row["wear_mm"]) for row in points)
    for case_id, evidence in adopted["row_evidence"].items():
        loading = (
            evidence["features"]["equivalent_duty"]
            + max(
                0.0,
                0.16 * evidence["features"]["contact_load"]
                + 0.10 * evidence["features"]["grit_load"]
                + 0.04 * evidence["features"]["concrete_share"],
            )
        )
        assert evidence["trained_estimate"] == pytest.approx(
            predict(curve, loading), abs=1e-9
        )
    # 被采用的轻量曲线确实接管了在线推理，而不是退回原曲线。
    assert any(
        adopted["row_evidence"][key]["trained_estimate"]
        != original["row_evidence"][key]["trained_estimate"]
        for key in adopted["row_evidence"]
    )
