import numpy as np
from scipy.spatial.transform import Rotation

from a2b.worst import add_healed, carry, pick_worst, right_offset


def test_pick_worst_lists_each_scene_once():
    base = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}
    x = {"a": 5.0, "b": 4.0, "c": 1.0, "d": 0.5}
    y = {"a": 9.0, "b": 1.0, "c": 3.0, "d": 2.0}
    assert pick_worst(base, {"x": x, "y": y}, 1) == {"a": "x", "c": "y"}


def test_add_healed_keeps_old_scenes_and_marks_both():
    assert add_healed({"a": "x", "b": "x"}, {"b": "y", "c": "y"}) == {
        "a": "x before healing", "b": "x before healing and y after healing", "c": "y after healing"}


def test_carry_moves_points_into_the_later_car_frame():
    r0, r = Rotation.from_euler("z", 90, degrees=True), Rotation.from_euler("z", 180, degrees=True)
    p0 = np.array([5.0, 5.0, 1.0])
    # the car drives 10 m ahead and turns 90 degrees left: that spot is its new origin, and 2 m further ahead is on its right
    p = r0.apply([10.0, 0, 0]) + p0
    assert np.allclose(carry(np.array([[10.0, 0, 0], [12.0, 0, 0]]), r0, p0, r, p), [[0, 0, 0], [0, -2, 0]])


def test_right_offset_is_positive_on_the_right_also_in_a_turn():
    straight = np.stack([np.arange(1.0, 6), np.zeros(5)], 1)
    assert np.allclose(right_offset(straight + [0, -2], straight)[:4], 2)  # y points left
    left_turn = np.array([[1.0, 0], [2, 0], [2, 1], [2, 2], [2, 3]])
    assert np.allclose(right_offset(np.array([[3.0, 2], [1.5, 2]]), left_turn), [1, -0.5])


def test_right_offset_ignores_the_jitter_of_a_standing_car():
    stop = np.array([[1.0, 0], [2, 0], [3, 0], [3, 0.01], [2.99, 0.01], [2.99, 0]])
    assert np.allclose(right_offset(np.array([[8.0, -2]]), stop), 2)
    assert np.allclose(right_offset(np.array([[8.0, -2]]), np.zeros((6, 2))), 2)
