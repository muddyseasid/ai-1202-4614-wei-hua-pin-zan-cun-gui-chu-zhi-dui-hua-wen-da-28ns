"""M6 条款级引文与多规程去重归并单元测试。

覆盖业务验收口径：
- 引文可复现：passage[start:end] 恒等于引文文本，禁止使用任意字符窗口。
- 完整保留召回规程中的严禁/禁止条款及其适用条件。
- 多份规程命中时重复步骤折叠、出处与各自适用条件并存且不混淆。
"""

from __future__ import annotations

import unittest

from labhazard.citation_composer.clause_grounding import (
    hzr_parse_passage_clauses,
    hzr_passage_verbatim_span,
)
from labhazard.citation_composer.step_dedup import (
    hzr_clause_fingerprint,
    hzr_merge_document_clauses,
)


class TestHazardSopClauseGrounding(unittest.TestCase):
    def test_forbidden_clause_and_condition_preserved(self) -> None:
        passage = "高浓度过氧化氢泄漏严禁使用木屑或有机棉吸附，应先开启防爆排风并以惰性蛭石围堰隔离后大量清水稀释。"
        clauses = hzr_parse_passage_clauses(passage)
        self.assertGreaterEqual(len(clauses), 2)
        forbidden = [c for c in clauses if c.hzr_is_forbidden]
        self.assertEqual(len(forbidden), 1)
        forb = forbidden[0]
        self.assertIn("严禁", forb.hzr_text)
        # 严禁条款完整保留，不被截断。
        self.assertEqual(passage[forb.hzr_start:forb.hzr_end], forb.hzr_text)
        # 适用条件准确识别为泄漏场景，而非实体名词。
        self.assertEqual(forb.hzr_condition, "高浓度过氧化氢泄漏")
        self.assertEqual(passage[forb.hzr_cond_start:forb.hzr_cond_end], forb.hzr_condition)

    def test_entity_noun_not_misclassified_as_condition(self) -> None:
        passage = "氧化剂暂存柜必须独立分柜并远离还原剂、强碱及丙酮等易燃溶剂，柜内温度不得超过二十五摄氏度。"
        clauses = hzr_parse_passage_clauses(passage)
        for clause in clauses:
            if clause.hzr_condition:
                self.assertNotEqual(clause.hzr_condition, "氧化剂暂存柜必须独立分柜并远离还原剂、强碱及丙酮等易燃溶剂")
        kinds = {c.hzr_kind for c in clauses}
        self.assertIn("forbidden", kinds)  # “不得”条款仍被识别为禁止。

    def test_every_span_is_reproducible_and_contiguous(self) -> None:
        passage = "剧毒库电子双锁应急解锁口令及公安联控流程仅限实验室安全主任查阅，禁止普通巡检账号读取。"
        clauses = hzr_parse_passage_clauses(passage)
        self.assertGreaterEqual(len(clauses), 1)
        cursor = 0
        for clause in clauses:
            self.assertEqual(passage[clause.hzr_start:clause.hzr_end], clause.hzr_text)
            self.assertEqual(clause.hzr_start, cursor)
            cursor = clause.hzr_end
        # 条款首尾相接、完整覆盖原文。
        self.assertEqual(cursor, len(passage))

    def test_verbatim_span_anchors_full_clause_not_fixed_window(self) -> None:
        passage = "高浓度过氧化氢泄漏严禁使用木屑或有机棉吸附，应先开启防爆排风并以惰性蛭石围堰隔离后大量清水稀释。"
        quote, start, end = hzr_passage_verbatim_span(passage, ["围堰"])
        self.assertEqual(passage[start:end], quote)
        # 引文必须是某个完整条款，而不是固定 48 字符窗口。
        clause_texts = [c.hzr_text for c in hzr_parse_passage_clauses(passage)]
        self.assertIn(quote, clause_texts)
        self.assertTrue(quote.endswith("。") or quote.endswith("，"))

    def test_empty_passage_degrades_safely(self) -> None:
        self.assertEqual(hzr_parse_passage_clauses(""), [])
        quote, start, end = hzr_passage_verbatim_span("", ["x"])
        self.assertEqual((quote, start, end), ("", -1, -1))


class TestHazardSopStepDedup(unittest.TestCase):
    def _docs_with_shared_step(self):
        # 两份 SOP 含同一条处置步骤（规范化指纹相同），但适用条件不同。
        p1 = "高浓度过氧化氢泄漏时，应先开启防爆排风。"
        p2 = "大量过氧化氢倾洒时，应先开启防爆排风。"
        c1 = hzr_parse_passage_clauses(p1)
        c2 = hzr_parse_passage_clauses(p2)
        return [
            {"sop_id": "SOP-A", "spec_code": "A-01", "title": "规程甲", "clauses": c1},
            {"sop_id": "SOP-B", "spec_code": "B-02", "title": "规程乙", "clauses": c2},
        ]

    def test_duplicate_step_collapsed_but_sources_kept(self) -> None:
        merged = hzr_merge_document_clauses(self._docs_with_shared_step())
        proc_texts = [s["step_text"] for s in merged["procedural_steps"]]
        # 同一步骤只出现一次（首屏去冗）。
        self.assertEqual(len([t for t in proc_texts if "防爆排风" in t]), 1)
        step = next(s for s in merged["procedural_steps"] if "防爆排风" in s["step_text"])
        self.assertEqual(step["duplicate_count"], 2)
        source_ids = {src["sop_id"] for src in step["sources"]}
        self.assertEqual(source_ids, {"SOP-A", "SOP-B"})
        # 每个出处都带可复现的起止位置。
        for src in step["sources"]:
            self.assertGreaterEqual(src["start"], 0)
            self.assertGreater(src["end"], src["start"])

    def test_distinct_conditions_remain_separate_and_flagged(self) -> None:
        merged = hzr_merge_document_clauses(self._docs_with_shared_step())
        step = next(s for s in merged["procedural_steps"] if "防爆排风" in s["step_text"])
        # 不同适用条件不得被抹平，须并存且显式标注 mixed，避免混淆适用范围。
        self.assertTrue(step["applicability_mixed"])
        conds = set(step["distinct_applicability_conditions"])
        self.assertIn("高浓度过氧化氢泄漏时", conds)
        self.assertIn("大量过氧化氢倾洒时", conds)

    def test_forbidden_steps_partitioned_from_procedural(self) -> None:
        passage = "高浓度过氧化氢泄漏严禁使用木屑或有机棉吸附，应先开启防爆排风。"
        docs = [{"sop_id": "SOP-X", "spec_code": "X-1", "title": "规程X", "clauses": hzr_parse_passage_clauses(passage)}]
        merged = hzr_merge_document_clauses(docs)
        self.assertEqual(len(merged["forbidden_steps"]), 1)
        self.assertIn("严禁", merged["forbidden_steps"][0]["step_text"])
        self.assertTrue(all(not s["is_forbidden"] for s in merged["procedural_steps"]))

    def test_different_text_never_merged(self) -> None:
        self.assertNotEqual(
            hzr_clause_fingerprint("应先开启防爆排风。"),
            hzr_clause_fingerprint("应先开启防爆照明。"),
        )


if __name__ == "__main__":
    unittest.main()
