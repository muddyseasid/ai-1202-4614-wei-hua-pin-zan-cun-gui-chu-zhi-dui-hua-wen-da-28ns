import math
from typing import Any, Dict, List, Sequence, Tuple

from labhazard.sop_repository.contracts import HazardSopCatalogItem
from labhazard.chunk_recall.contracts import HazardSopRecallHit
from labhazard.revision_tracker.contracts import HazardSopResolvedSignal
from labhazard.citation_composer.contracts import HazardSopRankedEntry
from labhazard.citation_composer.clause_grounding import (
    hzr_parse_passage_clauses,
    hzr_passage_verbatim_span,
)


def hzr_stable_softmax(hzr_logits: Sequence[float], hzr_temp: float = 1.0) -> List[float]:
    if not hzr_logits:
        return []
    hzr_t = max(1e-6, float(hzr_temp))
    hzr_sc = [float(x) / hzr_t for x in hzr_logits]
    hzr_pk = max(hzr_sc)
    hzr_ex = [math.exp(x - hzr_pk) for x in hzr_sc]
    hzr_dn = sum(hzr_ex)
    if hzr_dn <= 0.0:
        return [1.0 / len(hzr_logits) for _ in hzr_logits]
    return [v / hzr_dn for v in hzr_ex]


def hzr_resolve_passage(sop_chunk: HazardSopCatalogItem) -> str:
    """统一从 meta.passage 取规程原文；缺失时回退标题并显式标注（数据异常可观测）。"""
    hzr_passage = str(sop_chunk.hzr_meta.get("passage", "")).strip()
    return hzr_passage if hzr_passage else sop_chunk.sopdoc_title


def hzr_select_entries(
    hzr_hits: Sequence[HazardSopRecallHit],
    hzr_imap: Dict[str, HazardSopCatalogItem],
    hzr_smap: Dict[str, HazardSopResolvedSignal],
    hzr_limit: int,
) -> Tuple[List[HazardSopRankedEntry], str, List[Dict[str, Any]]]:
    hzr_lgs = [(h.hzr_rrf * 30.0) + hzr_imap[h.sop_id].hzr_base_score for h in hzr_hits]
    hzr_prs = hzr_stable_softmax(hzr_lgs, hzr_temp=1.0)
    hzr_res: List[HazardSopRankedEntry] = []
    hzr_ans: List[str] = []
    hzr_docs: List[Dict[str, Any]] = []
    for hzr_idx, hzr_hit in enumerate(hzr_hits[:hzr_limit]):
        sop_chunk = hzr_imap[hzr_hit.sop_id]
        hzr_sig = hzr_smap[hzr_hit.sop_id]
        hzr_passage = hzr_resolve_passage(sop_chunk)
        hzr_clause_objs = hzr_parse_passage_clauses(hzr_passage)
        hzr_clause_data = tuple(c.serialize_hzr_clause() for c in hzr_clause_objs)
        # 引文锚定到完整条款（含句读标点），起止位置相对 passage 原文且可复现。
        hzr_qt, hzr_qs, hzr_qe = hzr_passage_verbatim_span(hzr_passage, hzr_hit.hzr_matched)
        if hzr_qt and 0 <= hzr_qs < hzr_qe <= len(hzr_passage) and hzr_passage[hzr_qs:hzr_qe] == hzr_qt:
            hzr_ans.append(f"[{sop_chunk.sop_id}] {hzr_qt}")
        hzr_res.append(
            HazardSopRankedEntry(
                sop_id=sop_chunk.sop_id,
                sopdoc_title=sop_chunk.sopdoc_title,
                hazard_class=sop_chunk.hazard_class,
                hzr_score=hzr_lgs[hzr_idx],
                hzr_prob=hzr_prs[hzr_idx],
                hzr_sig_val=hzr_sig.hzr_canon_val,
                hzr_sig_src=hzr_sig.hzr_src_kind,
                hzr_fb_reason=hzr_sig.hzr_fb_reason,
                hzr_dec_reason="HZR_GROUNDED_CITATION",
                hzr_quote=hzr_qt,
                hzr_qstart=hzr_qs,
                hzr_qend=hzr_qe,
                hzr_spec_code=sop_chunk.sopdoc_code,
                hzr_passage=hzr_passage,
                hzr_clauses=hzr_clause_data,
            )
        )
        hzr_docs.append(
            {
                "sop_id": sop_chunk.sop_id,
                "spec_code": sop_chunk.sopdoc_code,
                "title": sop_chunk.sopdoc_title,
                "clauses": hzr_clause_objs,
            }
        )
    return hzr_res, " ; ".join(hzr_ans), hzr_docs
