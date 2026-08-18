"""
数据集与 E1 实验产物的**冻结字段约定**（JSONL 友好）。

规范正文见 ``docs/e1_protocol.md``；本文件提供键名常量与 TypedDict 占位，
供加载器与流水线统一引用。**实现须与协议一致**；未实现的字段可先不出现于写出结果，
但一旦写出则须符合此处类型与命名。

E2/E3、多模型协作不在本 schema 范围内。
"""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

# ---------------------------------------------------------------------------
# 协议版本（与 docs/e1_protocol.md、e1_pilot.yaml 中 protocol.version 对齐）
# ---------------------------------------------------------------------------

E1_PROTOCOL_VERSION = "1.0"

FIELD_PROTOCOL_VERSION = "protocol_version"

# ---------------------------------------------------------------------------
# GSM8K / 通用样本（数据加载）
# ---------------------------------------------------------------------------

FIELD_SAMPLE_ID = "sample_id"
FIELD_SPLIT = "split"
FIELD_QUESTION = "question"
FIELD_GOLD_ANSWER_RAW = "gold_answer_raw"
FIELD_GOLD_ANSWER_NORMALIZED = "gold_answer_normalized"
# 可选：加载器可写入，供主轨迹 / E2 按数据集选择答案规范化口径
FIELD_DATASET_NAME = "dataset_name"


class GSM8KSample(TypedDict):
    """
    单条样本在管线中的标准形态（可序列化为 JSONL 的一行）。

    以下字段由 ``gsm8k_loader`` 保证写出；``gold_answer_normalized`` 若无法解析则为空串。
    """

    sample_id: str
    split: str
    question: str
    gold_answer_raw: str
    gold_answer_normalized: str


class E1UnifiedSample(GSM8KSample, total=False):
    """GSM8K / MATH-500 / ceval_dev 等统一样本；``dataset_name`` 存在时主轨迹与 E2 按数据集规范化答案。"""

    dataset_name: str
    sample_metadata: NotRequired[dict[str, Any]]
    """可选；如 ``ceval_dev`` 的 ``subject`` / ``category``，主流程可原样透传写出。"""


# ---------------------------------------------------------------------------
# E1：主轨迹（main_trajectory JSONL）
# ---------------------------------------------------------------------------

FIELD_PROMPT = "prompt"
FIELD_RAW_RESPONSE = "raw_response"
FIELD_FINAL_ANSWER_RAW = "final_answer_raw"
FIELD_FINAL_ANSWER_NORMALIZED = "final_answer_normalized"
FIELD_IS_CORRECT = "is_correct"


class MainTrajectoryRecord(TypedDict):
    """主轨迹一行；定义见 ``docs/e1_protocol.md`` §7.1。"""

    sample_id: str
    question: str
    prompt: str
    raw_response: str
    final_answer_raw: str
    final_answer_normalized: str
    gold_answer: str
    is_correct: bool


class MainTrajectoryRecordExtended(MainTrajectoryRecord, total=False):
    """主轨迹扩展：若写出 ``gold_answer_normalized`` 可与 ``gold_answer`` 并存。"""

    gold_answer_normalized: str


# ---------------------------------------------------------------------------
# E1：Step 切分（segmented_trajectory JSONL）
# ---------------------------------------------------------------------------

FIELD_PARSED_STEPS = "parsed_steps"
FIELD_SEGMENT_MODE = "segment_mode"
FIELD_STEP_ID = "step_id"
FIELD_STEP_TEXT = "step_text"
FIELD_LINE_IDX = "line_idx"
FIELD_TOKEN_COUNT = "token_count"


class ReasoningStep(TypedDict, total=False):
    """单步推理片段；与 ``segmentation.step_segmenter`` 产物对齐。"""

    step_id: int
    step_text: str
    token_count: int
    line_idx: int


class SegmentedTrajectoryRecord(MainTrajectoryRecord):
    """切分后主轨迹；定义见 ``docs/e1_protocol.md`` §7.2。"""

    parsed_steps: list[ReasoningStep]
    segment_mode: str


class SegmentedTrajectoryRecordExtended(SegmentedTrajectoryRecord, total=False):
    """可选协议版本字段。"""

    protocol_version: str


# ---------------------------------------------------------------------------
# E1：Candidate 与单条 rollout
# ---------------------------------------------------------------------------

FIELD_CANDIDATE_ID = "candidate_id"
FIELD_CANDIDATE_TEXT = "candidate_text"
FIELD_FULL_ROLLOUT_TEXT = "full_rollout_text"


class CandidateStepItem(TypedDict, total=False):
    """候选步之一。"""

    candidate_id: int
    candidate_text: str


class SingleCandidateRolloutRecord(TypedDict, total=False):
    """单 candidate 的 greedy 续写结果。"""

    candidate_id: int
    candidate_text: str
    full_rollout_text: str
    final_answer_raw: str
    final_answer_normalized: str
    is_correct_against_gold: bool


class RolloutBundleRecord(TypedDict, total=False):
    """同一 ``(sample_id, step_index)`` 下多候选聚合；§7.4。"""

    sample_id: str
    step_id: int
    step_index: int
    question: str
    original_prompt: str
    gold_answer_normalized: str
    parsed_steps: list[ReasoningStep]
    candidate_rollouts: list[SingleCandidateRolloutRecord]


# ---------------------------------------------------------------------------
# E1：分叉标注（bifurcation JSONL）
# ---------------------------------------------------------------------------

FIELD_BIFURCATION_LABEL = "bifurcation_label"
FIELD_NUM_DISTINCT_ANSWERS = "num_distinct_answers"
FIELD_DISTINCT_ANSWER_SET = "distinct_answer_set"
FIELD_CANDIDATE_ANSWERS = "candidate_answers"
FIELD_ASSISTANT_PREFIX_BEFORE_STEP = "assistant_prefix_before_step"
FIELD_PREFIX_FINGERPRINT_SHA256_16 = "prefix_fingerprint_sha256_16"
FIELD_ORIGINAL_STEP_TEXT = "original_step_text"
FIELD_ORIGINAL_PATH_ANSWER = "original_path_answer"
FIELD_ORIGINAL_PATH_CORRECT = "original_path_correct"
FIELD_CPTP_WEAK = "cptp_weak"
FIELD_CPTP_STRONG = "cptp_strong"


class BifurcationLabelRecord(TypedDict, total=False):
    """分叉标注一行；定义见 ``docs/e1_protocol.md`` §5–§7.3。"""

    sample_id: str
    step_id: int
    step_index: int
    assistant_prefix_before_step: str
    prefix_fingerprint_sha256_16: str
    original_step_text: str
    candidate_step_texts: list[str]
    candidate_answers: list[str]
    num_distinct_answers: int
    distinct_answer_set: list[str]
    bifurcation_label: int
    cptp_weak: bool
    cptp_strong: bool
    original_path_answer: str
    gold_answer: str
    original_path_correct: bool
    protocol_version: str


# ---------------------------------------------------------------------------
# E1：人工抽查（audit JSON / JSONL）
# ---------------------------------------------------------------------------

FIELD_AUDIT_ID = "audit_id"
FIELD_VERDICT = "verdict"
FIELD_REVIEWER_ID = "reviewer_id"


class HumanAuditSampleRecord(TypedDict, total=False):
    """人工抽查样例；定义见 ``docs/e1_protocol.md`` §10。"""

    audit_id: str
    sample_id: str
    step_index: int
    segment_mode: str
    protocol_version: str
    main_final_answer_normalized: str
    gold_answer_normalized: str
    bifurcation_label: int
    cptp_weak: bool
    cptp_strong: bool
    distinct_answer_set: list[str]
    raw_response_excerpt: str
    assistant_prefix_excerpt: str
    reviewer_id: str
    verdict: str
    comment: str


# ---------------------------------------------------------------------------
# Pilot 敏感性报告（单 JSON 文件，非必须 JSONL）
# ---------------------------------------------------------------------------

class PilotSensitivityReportMeta(TypedDict, total=False):
    """``sensitivity_report.json`` 顶层元数据占位。"""

    config_path: str
    protocol_version: str
    segment_modes: list[str]
    top_k_values: list[int]
    step_indices: list[int]
    reference_top_k_for_mode_comparison: int
