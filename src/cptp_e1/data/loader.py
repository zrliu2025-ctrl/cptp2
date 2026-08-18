"""
从 data/ 读取评测或分析用样本。

GSM8K 请使用包 ``data.gsm8k_loader``（与 ``cptp_e1`` 并列，位于 ``src/data``）。
"""


def load_split_placeholder(path: str) -> list[dict]:
    """占位：返回空列表或最小假数据。"""
    _ = path
    return []
