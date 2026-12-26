from a2b.worst import add_healed, pick_worst


def test_pick_worst_lists_each_scene_once():
    base = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}
    x = {"a": 5.0, "b": 4.0, "c": 1.0, "d": 0.5}
    y = {"a": 9.0, "b": 1.0, "c": 3.0, "d": 2.0}
    assert pick_worst(base, {"x": x, "y": y}, 1) == {"a": "x", "c": "y"}


def test_add_healed_keeps_old_scenes_and_marks_both():
    assert add_healed({"a": "x", "b": "x"}, {"b": "y", "c": "y"}) == {
        "a": "x before healing", "b": "x before healing and y after healing", "c": "y after healing"}
