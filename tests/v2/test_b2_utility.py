import importlib.util
from pathlib import Path


def load_script():
    path = Path(__file__).resolve().parents[2] / "scripts/v2/generate_intervention_utility.py"
    spec = importlib.util.spec_from_file_location("b2_utility", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_sampling_prioritizes_fate_boundary_and_negative():
    module = load_script()
    rows = [
        {"step_index": 0, "boundary_label": 0, "fate_critical_label": 0},
        {"step_index": 1, "boundary_label": 1, "fate_critical_label": 1},
        {"step_index": 2, "boundary_label": 1, "fate_critical_label": 0},
        {"step_index": 3, "boundary_label": 0, "fate_critical_label": 0},
    ]
    assert module.select_steps(rows, 3, 0) == [0, 1, 2] or module.select_steps(rows, 3, 0) == [1, 2, 3]


def test_step_sampling_is_deterministic_and_capped():
    module = load_script()
    rows = [{"step_index": i, "boundary_label": 0, "fate_critical_label": 0} for i in range(9)]
    assert module.select_steps(rows, 3, 7) == module.select_steps(rows, 3, 7)
    assert len(module.select_steps(rows, 3, 7)) == 3
