from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_PATH = Path(__file__).parents[1] / "tools" / "classify_aj_free_actions.py"
_SPEC = spec_from_file_location("classify_aj_free_actions", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def _record(action, *, owner_target=0, terrain="land") -> dict:
    return {
        "teacher_role": "averagejoe",
        "free_action_target": True,
        "teacher_action": list(action),
        "turn": 4,
        "player": 0,
        "observation": [[
            ["general", 0, 9, True],
            [terrain, owner_target, 3, True],
        ]],
        "observable_actions": [[1, 0, 0, 0, 0], list(action)],
    }


def test_classifier_keeps_split_as_first_class() -> None:
    assert _MODULE.classify_record(_record([0, 0, 0, 3, 1])) == ("split", "split_action")


def test_classifier_prefers_transfer_before_visible_target_categories() -> None:
    assert _MODULE.classify_record(_record([0, 0, 0, 3, 0])) == ("transfer", "own_land_transfer")


def test_classifier_marks_unknown_destination_as_scout() -> None:
    record = _record([0, 0, 0, 3, 0], owner_target=None, terrain="unknown")
    record["observation"][0][1][3] = False
    assert _MODULE.classify_record(record) == ("scout", "unknown_destination")
