"""规程原文条款切分与严禁/禁止条款识别。

设计约束（对应业务验收口径）：
- 引文必须可复现：每个条款都带基于原文的字符级起止位置，``passage[start:end] == text`` 恒成立。
- 完整保留召回规程中的严禁、禁止条款及其适用条件，不做截断、不改写。
- 同一段原文按句读标点切分，禁止词只用于标注条款类型，绝不用于裁剪文本。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 条款分隔标点：句号/分号/感叹号/问号 + 逗号（中英文）。
# 顿号「、」不作为分隔符——它用于同一并列项内部枚举（如「还原剂、强碱」），切开反而破坏条款。
# 切分时标点归属前一个条款，条款之间不重叠、首尾相接，完整覆盖整段原文。
_HZR_CLAUSE_SPLIT_RE = re.compile(r"[。；;！!？?，,]")

# 严禁 / 禁止类关键词；命中其一即标记为强制约束（forbidden）条款。
_HZR_FORBIDDEN_KEYWORDS: Tuple[str, ...] = ("严禁", "禁止", "不得", "不准", "切勿")
# 义务/强制类关键词（“必须 / 应 / 须”），用于标注正面强制步骤，与禁止条款区分。
_HZR_MANDATORY_KEYWORDS: Tuple[str, ...] = ("必须", "应当", "应先", "务必", "须", "应")

# 适用条件（场景）后缀：片段以这些词收尾时才可能是条件，避免把“暂存柜”这类实体误判为条件。
_HZR_CONDITION_SUFFIXES: Tuple[str, ...] = (
    "时", "后", "前", "期间", "情形", "情况", "条件", "现场", "场所", "区域", "区内", "柜内", "库内",
)
# 适用条件（场景）关键词：强制词之前的前缀描述了泄漏/起火等处置场景时，认定为适用条件。
_HZR_SCENARIO_KEYWORDS: Tuple[str, ...] = (
    "泄漏", "泄露", "溢出", "渗漏", "起火", "着火", "火灾", "中毒", "灼伤", "污染", "爆炸", "倾洒",
)


@dataclass(frozen=True)
class HazardSopClause:
    """规程原文中切分出的单个条款，字符偏移均相对所属 passage。"""

    hzr_text: str
    hzr_start: int
    hzr_end: int
    hzr_kind: str  # forbidden | mandatory | procedural
    hzr_is_forbidden: bool
    hzr_condition: str
    hzr_cond_start: int
    hzr_cond_end: int
    hzr_markers: Tuple[str, ...] = field(default_factory=tuple)

    def serialize_hzr_clause(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "text": self.hzr_text,
            "start": self.hzr_start,
            "end": self.hzr_end,
            "clause_kind": self.hzr_kind,
            "is_forbidden": self.hzr_is_forbidden,
            "applicability": {
                "condition": self.hzr_condition,
                "start": self.hzr_cond_start,
                "end": self.hzr_cond_end,
            },
        }
        if self.hzr_markers:
            out["matched_markers"] = list(self.hzr_markers)
        return out


def hzr_split_clauses(hzr_passage: str) -> List[Tuple[int, int, str]]:
    """按句读/逗号把原文切成 (start, end, text)，保留标点、不丢字符、首尾相接。"""
    if not hzr_passage:
        return []
    hzr_pieces: List[Tuple[int, int, str]] = []
    hzr_cursor = 0
    for hzr_m in _HZR_CLAUSE_SPLIT_RE.finditer(hzr_passage):
        hzr_end = hzr_m.end()
        hzr_seg = hzr_passage[hzr_cursor:hzr_end]
        if hzr_seg.strip():
            hzr_pieces.append((hzr_cursor, hzr_end, hzr_seg))
        hzr_cursor = hzr_end
    if hzr_cursor < len(hzr_passage):
        hzr_seg = hzr_passage[hzr_cursor:]
        if hzr_seg.strip():
            hzr_pieces.append((hzr_cursor, len(hzr_passage), hzr_seg))
    return hzr_pieces


def _hzr_earliest_marker(hzr_text: str, hzr_keywords: Sequence[str]) -> Tuple[Optional[str], int]:
    hzr_best: Optional[str] = None
    hzr_best_pos = len(hzr_text) + 1
    for hzr_kw in hzr_keywords:
        hzr_pos = hzr_text.find(hzr_kw)
        if 0 <= hzr_pos < hzr_best_pos:
            hzr_best_pos = hzr_pos
            hzr_best = hzr_kw
    return hzr_best, (hzr_best_pos if hzr_best is not None else -1)


def _hzr_detect_markers(hzr_text: str, hzr_keywords: Sequence[str]) -> Tuple[str, ...]:
    return tuple(k for k in hzr_keywords if k in hzr_text)


def _hzr_extract_condition(
    hzr_seg_text: str, hzr_seg_start: int, hzr_force_pos: int
) -> Tuple[str, int, int]:
    """识别强制词之前（或独立场景子句）的适用条件前缀。

    条件片段携带相对 passage 的绝对偏移，保证可复现。不满足场景特征时返回空串与 (-1,-1)。
    """
    # 优先取强制词锚点之前的前缀；没有强制词时仅当整条本身以条件后缀结尾才视为场景子句。
    if hzr_force_pos >= 0:
        hzr_cut = hzr_force_pos
    elif hzr_seg_text.rstrip("，,。；;！!？?").endswith(_HZR_CONDITION_SUFFIXES):
        hzr_cut = len(hzr_seg_text.rstrip("，,。；;！!？?"))
    else:
        return "", -1, -1
    if hzr_cut <= 0:
        return "", -1, -1
    hzr_prefix = hzr_seg_text[:hzr_cut]
    hzr_is_scenario = hzr_prefix.endswith(_HZR_CONDITION_SUFFIXES) or any(
        kw in hzr_prefix for kw in _HZR_SCENARIO_KEYWORDS
    )
    if not hzr_is_scenario:
        return "", -1, -1
    return hzr_prefix, hzr_seg_start, hzr_seg_start + hzr_cut


def _hzr_is_standalone_scenario(hzr_seg_text: str) -> bool:
    """判断是否为独立场景子句（如“高浓度过氧化氢泄漏时，”）：无强制词且以条件后缀收尾。"""
    hzr_core = hzr_seg_text.rstrip("，,。；;！!？?")
    if not hzr_core.endswith(_HZR_CONDITION_SUFFIXES):
        return False
    if _hzr_earliest_marker(hzr_core, _HZR_FORBIDDEN_KEYWORDS)[0] is not None:
        return False
    if _hzr_earliest_marker(hzr_core, _HZR_MANDATORY_KEYWORDS)[0] is not None:
        return False
    return True


def hzr_parse_passage_clauses(hzr_passage: str) -> List[HazardSopClause]:
    """把一段规程原文切成结构化条款列表，严禁/禁止条款完整保留并标注适用条件。"""
    hzr_raw: List[HazardSopClause] = []
    for hzr_start, hzr_end, hzr_seg in hzr_split_clauses(hzr_passage):
        hzr_forb = _hzr_detect_markers(hzr_seg, _HZR_FORBIDDEN_KEYWORDS)
        hzr_mand = _hzr_detect_markers(hzr_seg, _HZR_MANDATORY_KEYWORDS)
        if hzr_forb:
            hzr_kind = "forbidden"
            _, hzr_force_pos = _hzr_earliest_marker(hzr_seg, _HZR_FORBIDDEN_KEYWORDS)
        elif hzr_mand:
            hzr_kind = "mandatory"
            _, hzr_force_pos = _hzr_earliest_marker(hzr_seg, _HZR_MANDATORY_KEYWORDS)
        else:
            hzr_kind = "procedural"
            hzr_force_pos = -1
        # 适用条件识别对全部条款生效；无强制词锚点时从条款起点寻找场景前缀。
        hzr_cond, hzr_cs, hzr_ce = _hzr_extract_condition(
            hzr_seg, hzr_start, hzr_force_pos if hzr_force_pos >= 0 else len(hzr_seg)
        )
        hzr_raw.append(
            HazardSopClause(
                hzr_text=hzr_seg,
                hzr_start=hzr_start,
                hzr_end=hzr_end,
                hzr_kind=hzr_kind,
                hzr_is_forbidden=bool(hzr_forb),
                hzr_condition=hzr_cond,
                hzr_cond_start=hzr_cs,
                hzr_cond_end=hzr_ce,
                hzr_markers=tuple(hzr_forb or hzr_mand),
            )
        )

    # 独立场景子句作为紧随其后的强制/禁止条款的适用条件（如“…泄漏时，应先…”）。
    hzr_out: List[HazardSopClause] = []
    hzr_pending_cond: Optional[HazardSopClause] = None
    for hzr_clause in hzr_raw:
        if _hzr_is_standalone_scenario(hzr_clause.hzr_text):
            hzr_pending_cond = hzr_clause
            hzr_out.append(hzr_clause)
            continue
        if hzr_pending_cond is not None and hzr_clause.hzr_kind in ("forbidden", "mandatory") and not hzr_clause.hzr_condition:
            hzr_core = hzr_pending_cond.hzr_text.rstrip("，,。；;！!？?")
            hzr_clause = HazardSopClause(
                hzr_text=hzr_clause.hzr_text,
                hzr_start=hzr_clause.hzr_start,
                hzr_end=hzr_clause.hzr_end,
                hzr_kind=hzr_clause.hzr_kind,
                hzr_is_forbidden=hzr_clause.hzr_is_forbidden,
                hzr_condition=hzr_core,
                hzr_cond_start=hzr_pending_cond.hzr_start,
                hzr_cond_end=hzr_pending_cond.hzr_end - (len(hzr_pending_cond.hzr_text) - len(hzr_core)),
                hzr_markers=hzr_clause.hzr_markers,
            )
            hzr_pending_cond = None
        else:
            hzr_pending_cond = None
        hzr_out.append(hzr_clause)
    return hzr_out


def hzr_passage_verbatim_span(
    hzr_passage: str, hzr_qterms: Sequence[str]
) -> Tuple[str, int, int]:
    """整段原文的可复现引文：返回命中查询词所在的完整条款（含标点），无锚点则取首个条款。

    引文始终覆盖完整句，不再使用固定字符数的任意窗口。
    """
    if not hzr_passage:
        return "", -1, -1
    hzr_clauses = hzr_parse_passage_clauses(hzr_passage)
    if not hzr_clauses:
        return hzr_passage, 0, len(hzr_passage)
    hzr_lower = hzr_passage.lower()
    hzr_anchor: Optional[HazardSopClause] = None
    for hzr_t in hzr_qterms:
        if not hzr_t:
            continue
        hzr_pos = hzr_lower.find(hzr_t.lower())
        if hzr_pos < 0:
            continue
        for hzr_c in hzr_clauses:
            if hzr_c.hzr_start <= hzr_pos < hzr_c.hzr_end:
                hzr_anchor = hzr_c
                break
        if hzr_anchor is not None:
            break
    if hzr_anchor is None:
        hzr_anchor = hzr_clauses[0]
    return hzr_passage[hzr_anchor.hzr_start:hzr_anchor.hzr_end], hzr_anchor.hzr_start, hzr_anchor.hzr_end
