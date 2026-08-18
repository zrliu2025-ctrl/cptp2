"""
E2 实验产物与中间结构的字段约定。

以 ``dataclass`` 定义核心行类型，键名稳定、便于 JSONL 序列化；
``to_dict`` / ``from_dict`` 用于读写与管线传递。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, NotRequired, TypedDict

# ---------------------------------------------------------------------------
# 协议版本（与后续 docs 对齐）
# ---------------------------------------------------------------------------

E2_PROTOCOL_VERSION = "0.2"

FIELD_E2_PROTOCOL_VERSION = "e2_protocol_version"


def _row_from_dict(cls: type, d: dict[str, Any]) -> Any:
    """仅用 dataclass 已声明字段名从 dict 构造实例，忽略未知键。"""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# 核心 JSONL 行类型
# ---------------------------------------------------------------------------


@dataclass
class CandidateRollout:
    """
    单条「步 × 候选分支」的 rollout 记录；一行 JSONL 对应一次候选续写结果。

    ``step_index`` 为当前步在整条推理链中的下标（0-based）。
    ``position_ratio`` 建议为 ``step_index / max(num_steps - 1, 1)`` 或协议约定的归一化位置，便于跨长度比较。
    """

    sample_id: str = ""
    """样本唯一标识，与 E1 主轨迹一致。"""
    question: str = ""
    """题干文本（可选缓存，便于离线审查）。"""
    step_index: int = -1
    """当前步下标（0-based）；未知时为 -1。"""
    num_steps: int = -1
    """该样本解析后的总步数；未知时为 -1。"""
    position_ratio: float = -1.0
    """归一化位置 ∈ [0,1]（或协议约定）；未知可为 -1。"""
    prefix_text: str = ""
    """截至当前步之前的轨迹前缀（不含本步）。"""
    original_step_text: str = ""
    """主轨迹上该步原文。"""
    candidate_text: str = ""
    """本分支采用的候选改写 / 扰动步文本（与主步对位）。"""
    rollout_text: str = ""
    """自候选点起的续写全文（或协议定义的片段）。"""
    final_answer_raw: str = ""
    """该 rollout 抽取前的原始答案串。"""
    final_answer_normalized: str = ""
    """规范化后的数值/表达式答案，便于与 gold 对齐。"""
    is_correct: bool = False
    """该分支最终答案是否与 gold 一致。"""
    distinct_answer_count: int = -1
    """同一步多分支中不同最终答案的种数；单分支或未统计时为 -1。"""
    boundary_label: int | None = None
    """可选：该步/分支上的边界类标签（整数枚举，与协议表对齐）。"""
    fate_critical_label: int | None = None
    """可选：命运关键步标签（整数枚举）；未标注为 None。"""
    e2_protocol_version: str = E2_PROTOCOL_VERSION
    """本行 schema 版本，写入 JSONL 便于后向兼容。"""

    def to_dict(self) -> dict[str, Any]:
        """转为可 ``json.dumps`` 的扁平 dict（含 None 则序列化为 null）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateRollout:
        return _row_from_dict(cls, d)


@dataclass(frozen=True)
class E2StepFrame:
    """单步 lookahead 的静态上下文（与是否有候选进入 rollout 无关）；空分支时用于填 ``StepBoundaryRecord``。"""

    sample_id: str
    question: str
    step_index: int
    num_steps: int
    position_ratio: float
    prefix_text: str
    original_step_text: str


def _coerce_candidate_rollouts(value: Any) -> list[CandidateRollout]:
    """JSONL 反序列化：``list[dict]`` / 已是实例的列表 → ``list[CandidateRollout]``。"""
    if value is None:
        return []
    if not isinstance(value, list):
        return []
    out: list[CandidateRollout] = []
    for item in value:
        if isinstance(item, CandidateRollout):
            out.append(item)
        elif isinstance(item, dict):
            out.append(CandidateRollout.from_dict(item))
    return out


@dataclass
class StepBoundaryRecord:
    """
    步级边界标注记录：在固定 ``step_index`` 上汇总分叉 / lookahead 信息后的标签行。

    可与扁平多行 ``CandidateRollout`` JSONL 关联；亦可在本行内嵌 ``candidate_rollouts`` 便于一步一文件。

    **关键字段（后续管线）**：``sample_id``、``step_index``、``original_step_text``、
    ``candidate_rollouts``、``boundary_label``、``fate_critical_label``。
    """

    sample_id: str = ""
    question: str = ""
    step_index: int = -1
    num_steps: int = -1
    position_ratio: float = -1.0
    prefix_text: str = ""
    original_step_text: str = ""
    candidate_text: str = ""
    """代表性候选文本（如众包步、或置空由多行 CandidateRollout 承载）。"""
    rollout_text: str = ""
    """代表性 rollout 摘要或置空。"""
    final_answer_raw: str = ""
    final_answer_normalized: str = ""
    is_correct: bool = False
    """主轨迹该样本最终是否正确（或协议规定的步级正确性）。"""
    distinct_answer_count: int = -1
    """该步多分支答案去重后的个数。"""
    raw_candidate_count: int | None = None
    """候选生成后、去重前条数（与 ``E2LookaheadSampler`` 对齐时可写）。"""
    dedup_candidate_count: int | None = None
    """去重后、质量过滤前的条数。"""
    filtered_candidate_count: int | None = None
    """过滤后实际进入 rollout 的条数。"""
    filtered_out_reasons: dict[str, int] = field(default_factory=dict)
    """被过滤候选的简要计数，如 ``prompt_leak_en``、``too_long`` 等。"""
    boundary_label: int | None = None
    """边界判定标签（整数）；未判定为 None。"""
    fate_critical_label: int | None = None
    """命运关键判定；未判定为 None。"""
    candidate_rollouts: list[CandidateRollout] = field(default_factory=list)
    """该步下全部候选 rollout（嵌套结构）；``to_dict`` 中每项为 dict，便于 JSON 数组存储。"""
    e2_protocol_version: str = E2_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        """含 ``candidate_rollouts`` 时递归为 ``list[dict]``，与 ``json.dumps`` 兼容。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StepBoundaryRecord:
        names = {f.name for f in fields(cls)}
        raw = {k: v for k, v in d.items() if k in names}
        raw["candidate_rollouts"] = _coerce_candidate_rollouts(raw.get("candidate_rollouts"))
        fr = raw.get("filtered_out_reasons")
        if fr is None or not isinstance(fr, dict):
            raw["filtered_out_reasons"] = {}
        else:
            raw["filtered_out_reasons"] = {str(k): int(v) for k, v in fr.items() if isinstance(v, (int, float))}
        return cls(**raw)


@dataclass
class ProbeDatasetRow:
    """
    由 ``boundary_labels.jsonl`` 导出的**最小** probe 特征行（一步一行，与输入行数 1:1）。

    核心列为训练/推断所需；``num_steps`` / ``split`` / ``e2_protocol_version`` 为少量调试与版本字段。

    ``step_entropy`` / ``top*_prob`` / ``top1_top2_gap`` 由行内 ``candidate_rollouts`` 的非空
    ``final_answer_normalized`` 经验分布得到（与边界标签所用 rollout 集合一致）。
    """

    sample_id: str = ""
    step_index: int = -1
    position_ratio: float = -1.0
    step_char_len: int = 0
    step_token_len_est: int = 0
    step_entropy: float = 0.0
    top1_prob: float = 0.0
    top2_prob: float = 0.0
    top1_top2_gap: float = 0.0
    boundary_label: int | None = None
    fate_critical_label: int | None = None
    num_steps: int = -1
    split: str = "train"
    e2_protocol_version: str = E2_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProbeDatasetRow:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class ProbeExample:
    """
    Probe 模型的一条训练/推断样本：上下文文本 + 统计特征位 + 监督标签。

    具体特征向量若单独存储，可通过 ``sample_id`` / ``step_index`` join；
    本行仍可携带完整文本字段供调试与可解释性。
    """

    sample_id: str = ""
    question: str = ""
    step_index: int = -1
    num_steps: int = -1
    position_ratio: float = -1.0
    step_char_len: int = 0
    """``original_step_text`` 的字符长度（``len(text)``，含空白）。"""
    step_token_len_est: int = 0
    """步文本 token 数极简估计（与 ``e2.probe_dataset.estimate_step_token_len`` 对齐）。"""
    prefix_text: str = ""
    original_step_text: str = ""
    candidate_text: str = ""
    rollout_text: str = ""
    final_answer_raw: str = ""
    final_answer_normalized: str = ""
    is_correct: bool = False
    distinct_answer_count: int = -1
    boundary_label: int | None = None
    fate_critical_label: int | None = None
    split: str = "train"
    """数据划分：train / val / test 等。"""
    candidate_rollouts: list[CandidateRollout] = field(default_factory=list)
    """可选：内嵌多分支，与 ``StepBoundaryRecord`` 对齐便于 probe 特征构造。"""
    e2_protocol_version: str = E2_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProbeExample:
        names = {f.name for f in fields(cls)}
        raw = {k: v for k, v in d.items() if k in names}
        raw["candidate_rollouts"] = _coerce_candidate_rollouts(raw.get("candidate_rollouts"))
        return cls(**raw)


@dataclass
class TriggerEvalRecord:
    """
    触发策略离线评估的一行：完整上下文字段 + 分数、阈值与决策结果。

    ``trigger_score`` 为 probe 或其它打分器的输出；``should_trigger`` 为应用阈值后的布尔决策。
    """

    sample_id: str = ""
    question: str = ""
    step_index: int = -1
    num_steps: int = -1
    position_ratio: float = -1.0
    prefix_text: str = ""
    original_step_text: str = ""
    candidate_text: str = ""
    rollout_text: str = ""
    final_answer_raw: str = ""
    final_answer_normalized: str = ""
    is_correct: bool = False
    distinct_answer_count: int = -1
    boundary_label: int | None = None
    fate_critical_label: int | None = None
    trigger_score: float = 0.0
    """触发打分（越大越倾向触发）；具体语义由 probe/策略定义。"""
    threshold: float = 0.5
    """判定 ``should_trigger`` 时使用的阈值。"""
    should_trigger: bool = False
    """是否触发外部机制（路由、第二模型等）。"""
    e2_protocol_version: str = E2_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TriggerEvalRecord:
        return _row_from_dict(cls, d)


# ---------------------------------------------------------------------------
# 向后兼容别名与辅助类型
# ---------------------------------------------------------------------------

BoundaryLabelRecord = StepBoundaryRecord
"""与 ``StepBoundaryRecord`` 同义；旧代码中「边界 JSONL 一行」的指称。"""


# ---------------------------------------------------------------------------
# 其它（数据集构建等仍可能用到的轻量约定）
# ---------------------------------------------------------------------------


@dataclass
class E2SampleRef:
    """指向单条样本的轻量引用（训练 / 评估索引用）。"""

    sample_id: str
    split: str = "train"
    meta: dict[str, Any] = field(default_factory=dict)


class ProbeFeatureRow(TypedDict, total=False):
    """Probe 特征表一行（与稠密特征向量并存时的最小约定）。"""

    sample_id: str
    features: list[float]
    label: NotRequired[int]


@dataclass
class ProbeTrainArtifacts:
    """训练产物路径占位。"""

    checkpoint_path: str
    metrics_path: str
