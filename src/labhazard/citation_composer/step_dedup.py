"""多规程命中时的重复步骤归并（手机首屏去冗）与适用条件防混淆。

业务背景：双氧水泄漏与配伍禁忌查询常同时命中多份 SOP，其中存在语义重复的处置步骤，
逐条铺开挤占手机首屏；但各 SOP 的适用条件不同，简单合并又会混淆适用范围。

归并策略：
- 以条款文本的规范化指纹（去标点/空白）判定重复，原文不同则绝不合并。
- 同指纹条款折叠为一个“归并步骤”，但完整保留每条出处（sop_id + 起止位置）与
  各自的适用条件；不同适用条件以列表并存并显式标注，不做抹平。
- 严禁/禁止条款单独成区且不参与普通步骤去重，确保强制约束始终在首屏可见。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from labhazard.citation_composer.clause_grounding import HazardSopClause

_HZR_NORM_RE = re.compile(r"[\s，,。；;！!？?、]+")


@dataclass(frozen=True)
class HazardSopClauseSource:
    sop_id: str
    hzr_start: int
    hzr_end: int
    hzr_condition: str
    hzr_cond_start: int
    hzr_cond_end: int
    hzr_spec_code: str
    hzr_title: str

    def serialize_hzr_source(self) -> Dict[str, Any]:
        return {
            "sop_id": self.sop_id,
            "spec_code": self.hzr_spec_code,
            "title": self.hzr_title,
            "start": self.hzr_start,
            "end": self.hzr_end,
            "applicability": {
                "condition": self.hzr_condition,
                "start": self.hzr_cond_start,
                "end": self.hzr_cond_end,
            },
        }


@dataclass(frozen=True)
class HazardSopMergedStep:
    hzr_text: str
    hzr_clause_kind: str
    hzr_is_forbidden: bool
    hzr_fingerprint: str
    hzr_sources: Tuple[HazardSopClauseSource, ...] = field(default_factory=tuple)

    def serialize_hzr_step(self) -> Dict[str, Any]:
        hzr_conditions = sorted({s.hzr_condition for s in self.hzr_sources if s.hzr_condition})
        return {
            "step_text": self.hzr_text,
            "clause_kind": self.hzr_clause_kind,
            "is_forbidden": self.hzr_is_forbidden,
            "duplicate_count": len(self.hzr_sources),
            "distinct_applicability_conditions": hzr_conditions,
            "applicability_mixed": len(hzr_conditions) > 1,
            "sources": [s.serialize_hzr_source() for s in self.hzr_sources],
        }


def hzr_clause_fingerprint(hzr_text: str) -> str:
    """规范化指纹：去除句读标点与空白后比较，仅用于判重，不改变任何引文原文。"""
    return _HZR_NORM_RE.sub("", hzr_text)


def hzr_merge_document_clauses(
    hzr_docs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """把多份召回 SOP 的条款折叠为去重步骤集合。

    入参每个元素为 dict，键：sop_id / spec_code / title / clauses（HazardSopClause 列表）。
    返回 forbidden_steps 与 procedural_steps 两个有序归并区，均稳定可复现。
    """
    hzr_forbidden: Dict[str, HazardSopMergedStep] = {}
    hzr_procedural: Dict[str, HazardSopMergedStep] = {}
    hzr_forbidden_order: List[str] = []
    hzr_procedural_order: List[str] = []

    for hzr_doc in hzr_docs:
        hzr_sop_id = str(hzr_doc["sop_id"])
        hzr_spec = str(hzr_doc.get("spec_code", ""))
        hzr_title = str(hzr_doc.get("title", ""))
        for hzr_clause in hzr_doc.get("clauses", ()):  # type: HazardSopClause
            hzr_fp = hzr_clause_fingerprint(hzr_clause.hzr_text)
            hzr_src = HazardSopClauseSource(
                sop_id=hzr_sop_id,
                hzr_start=hzr_clause.hzr_start,
                hzr_end=hzr_clause.hzr_end,
                hzr_condition=hzr_clause.hzr_condition,
                hzr_cond_start=hzr_clause.hzr_cond_start,
                hzr_cond_end=hzr_clause.hzr_cond_end,
                hzr_spec_code=hzr_spec,
                hzr_title=hzr_title,
            )
            hzr_bucket = hzr_forbidden if hzr_clause.hzr_is_forbidden else hzr_procedural
            hzr_order = hzr_forbidden_order if hzr_clause.hzr_is_forbidden else hzr_procedural_order
            if hzr_fp in hzr_bucket:
                hzr_prev = hzr_bucket[hzr_fp]
                hzr_bucket[hzr_fp] = HazardSopMergedStep(
                    hzr_text=hzr_prev.hzr_text,
                    hzr_clause_kind=hzr_prev.hzr_clause_kind,
                    hzr_is_forbidden=hzr_prev.hzr_is_forbidden,
                    hzr_fingerprint=hzr_fp,
                    hzr_sources=hzr_prev.hzr_sources + (hzr_src,),
                )
            else:
                hzr_bucket[hzr_fp] = HazardSopMergedStep(
                    hzr_text=hzr_clause.hzr_text,
                    hzr_clause_kind=hzr_clause.hzr_kind,
                    hzr_is_forbidden=hzr_clause.hzr_is_forbidden,
                    hzr_fingerprint=hzr_fp,
                    hzr_sources=(hzr_src,),
                )
                hzr_order.append(hzr_fp)

    return {
        "forbidden_steps": [hzr_forbidden[fp].serialize_hzr_step() for fp in hzr_forbidden_order],
        "procedural_steps": [hzr_procedural[fp].serialize_hzr_step() for fp in hzr_procedural_order],
    }
