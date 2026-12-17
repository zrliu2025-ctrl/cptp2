from e3.collaborator import DecodeConfig, run_guarded_trigger_once_then_continue
from e3.strategies import TriggerSelection


class FakeService:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def complete_chat(self, *_args, **_kwargs):
        return next(self.outputs), {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}


SAMPLE = {"sample_id": "x", "question": "What is 1+1?", "answer": "2"}
STEPS = [{"step_index": 0, "step_text": "1+1=2", "start_char": 0, "end_char": 5}]
SOLO = "1+1=2\n#### 2\n"


def run(verdict):
    return run_guarded_trigger_once_then_continue(
        SAMPLE,
        FakeService(["checked revision\n#### 3\n"]),
        FakeService(["advice", verdict]),
        DecodeConfig(),
        segment_mode="newline",
        max_tokens_per_step=50,
        trigger=TriggerSelection(0, [0], "test"),
        solo_raw_precomputed=SOLO,
        parsed_steps_precomputed=STEPS,
    )


def test_guard_keeps_solo_by_default():
    trace = run("KEEP_SOLO")
    assert trace.final_raw_response == SOLO
    assert trace.exit_reason == "guarded_keep_solo"


def test_guard_accepts_only_exact_revised_verdict():
    accepted = run("ACCEPT_REVISED")
    malformed = run("I think ACCEPT_REVISED")
    assert accepted.final_raw_response.endswith("#### 3\n")
    assert accepted.exit_reason == "guarded_accept_revised"
    assert malformed.final_raw_response == SOLO
