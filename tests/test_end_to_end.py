"""端到端集成测试：覆盖 HTTP API、CLI 子命令、乐观锁、回滚、陈旧回执 409 与重启持久化。"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, Tuple

from labhazard.cli import run_hzr_cli
from labhazard.db_store import LabSafetyLedger
from labhazard.http_app import create_hzr_http_server
from labhazard.pipeline import HazardQaPipeline
from labhazard.seed_loader import load_hzr_baseline_seed


class TestHazardSopEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "labhazard_e2e.sqlite3"
        self.store = LabSafetyLedger(self.db_path)
        load_hzr_baseline_seed(self.store.connection)
        self.pipe = HazardQaPipeline(self.store)
        self.server = create_hzr_http_server("127.0.0.1", 0, self.pipe)
        self.port = int(self.server.server_address[1])
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.0)
        self.store.close()
        self._tmp.cleanup()

    def _http(self, method: str, path: str, body: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return int(err.code), json.loads(err.read().decode("utf-8"))

    def test_http_healthz_routes_and_query(self) -> None:
        st, hz = self._http("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(hz["status"], "ok")
        self.assertEqual(hz["journal_mode"], "wal")

        st, rt = self._http("GET", "/routes")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(rt["routes"]), 10)

        st, qr = self._http(
            "POST",
            "/api/v1/guidance",
            {'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']},
        )
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(qr["sop_citations"]), 1)
        self.assertTrue(bool(qr["receipt"]["receipt_id"]))

    def test_http_stage_publish_restore_and_conflict(self) -> None:
        rows = [{'item_id': 'HZR-1406', 'title': '过氧化氢强氧化剂泄漏应急规程 废液中和接收', 'zone': '氧化剂类', 'code': 'SOP-OX-06', 'tags': ['过氧化氢强氧化剂泄漏应急规程', '废液', '中和'], 'base_metric': 0.95, 'base_score': 0.9, 'exposure_pos': 2, 'is_new': True, 'tenant': 'chem_safety', 'roles': ['inspector', 'officer', 'director'], 'passage': '稀释后的过氧化氢冲洗液须导入专用还原中和槽，确认过氧化物试纸阴性后方可转运。', 'window_start': '2026-01-01T00:00:00Z', 'window_end': '2027-06-01T00:00:00Z'}, {'item_id': 'HZR-BAD', 'title': '', 'zone': '', 'code': '', 'tags': [], 'base_metric': -2.0, 'base_score': 0.2}]
        st, stg = self._http("POST", "/api/v1/catalog/stage", {"batch_id": "e2e-b1", "rows": rows, "at": "2026-12-02T11:00:00Z"})
        self.assertEqual(st, 200)
        self.assertEqual(stg["accepted_count"], 1)
        self.assertEqual(len(stg["rejected"]), 1)

        st_bad, _ = self._http("POST", "/api/v1/catalog/publish", {"batch_id": "e2e-b1", "expected_generation": 9, "at": "2026-12-02T11:01:00Z"})
        self.assertEqual(st_bad, 409)

        st_ok, pub = self._http("POST", "/api/v1/catalog/publish", {"batch_id": "e2e-b1", "expected_generation": 1, "at": "2026-12-02T11:02:00Z"})
        self.assertEqual(st_ok, 200)
        self.assertEqual(pub["generation"], 2)

        st_res, rest = self._http("POST", "/api/v1/catalog/restore", {"target_generation": 1, "expected_generation": 2, "at": "2026-12-02T11:03:00Z"})
        self.assertEqual(st_res, 200)
        self.assertEqual(rest["generation"], 3)

    def test_http_stale_receipt_returns_409_and_reload_persists(self) -> None:
        st, qr = self._http("POST", "/api/v1/guidance", {'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']})
        self.assertEqual(st, 200)
        rid = qr["receipt"]["receipt_id"]

        st_v1, v1 = self._http("GET", f"/api/v1/receipts/{rid}")
        self.assertEqual(st_v1, 200)
        self.assertTrue(v1["valid"])

        self._http(
            "POST",
            "/api/v1/lexicon",
            {
                "rule_id": "L-E2E-01",
                "source": "联调别名",
                "canonical": "联调规范词",
                "priority": 15,
                "equiv_group": "e2e-grp",
                "at": "2026-12-02T11:10:00Z",
            },
        )
        st_fb, fb = self._http("POST", f"/api/v1/receipts/{rid}/feedback", {"note": "stale", "at": "2026-12-02T11:11:00Z"})
        self.assertEqual(st_fb, 409)
        self.assertFalse(fb["check"]["valid"])

    def test_http_restriction_survives_restore(self) -> None:
        rows = [{'item_id': 'HZR-1406', 'title': '过氧化氢强氧化剂泄漏应急规程 废液中和接收', 'zone': '氧化剂类', 'code': 'SOP-OX-06', 'tags': ['过氧化氢强氧化剂泄漏应急规程', '废液', '中和'], 'base_metric': 0.95, 'base_score': 0.9, 'exposure_pos': 2, 'is_new': True, 'tenant': 'chem_safety', 'roles': ['inspector', 'officer', 'director'], 'passage': '稀释后的过氧化氢冲洗液须导入专用还原中和槽，确认过氧化物试纸阴性后方可转运。', 'window_start': '2026-01-01T00:00:00Z', 'window_end': '2027-06-01T00:00:00Z'}]
        self._http("POST", "/api/v1/catalog/stage", {"batch_id": "e2e-b2", "rows": rows, "at": "2026-12-02T11:00:00Z"})
        self._http("POST", "/api/v1/catalog/publish", {"batch_id": "e2e-b2", "expected_generation": 1, "at": "2026-12-02T11:01:00Z"})
        self._http(
            "POST",
            "/api/v1/restrictions",
            {
                "item_id": "HZR-1401",
                "reason": "HZR_E2E_HOLD",
                "win_start": "2026-01-01T00:00:00Z",
                "win_end": "2027-01-01T00:00:00Z",
                "suspended": True,
                "at": "2026-12-02T11:02:00Z",
            },
        )
        self._http("POST", "/api/v1/catalog/restore", {"target_generation": 1, "expected_generation": 2, "at": "2026-12-02T11:03:00Z"})
        st, qr = self._http("POST", "/api/v1/guidance", {'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']})
        self.assertEqual(st, 200)
        returned_ids = {item["sop_id"] for item in qr["sop_citations"]}
        self.assertNotIn("HZR-1401", returned_ids)

    def test_cli_status_query_and_dirty_demo(self) -> None:
        cli_db = str(Path(self._tmp.name) / "cli_demo.sqlite3")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_hzr_cli(["--db", cli_db, "status"])
        self.assertEqual(rc, 0)
        st_data = json.loads(buf.getvalue())
        self.assertEqual(st_data["editions"]["catalog"], 1)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = run_hzr_cli(["--db", cli_db, "demo-dirty"])
        self.assertEqual(rc2, 0)
        dirty_out = json.loads(buf2.getvalue())
        self.assertGreaterEqual(len(dirty_out["stage_isolation"]["rejected"]), 1)

    def test_guidance_carries_reproducible_citations_and_forbidden_clauses(self) -> None:
        """带出处应急答复：引文可复现、严禁/禁止条款完整、多规程去重区可用。"""
        st, qr = self._http(
            "POST",
            "/api/v1/guidance",
            {'text': '双氧水漏液处理 配伍禁忌', 'at': '2026-12-02T10:00:00Z', 'user_id': 'lab-officer-01'},
        )
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(qr["sop_citations"]), 1)
        for entry in qr["sop_citations"]:
            passage = entry["source_passage"]
            citation = entry["citation"]
            # 引文按起止位置可从原文复现同一段，不允许任意字符窗口。
            self.assertTrue(citation["reproducible"])
            self.assertEqual(passage[citation["start"]:citation["end"]], citation["quote"])
            # 每条召回 SOP 都带结构化条款。
            self.assertGreaterEqual(len(entry["clauses"]), 1)
        # 至少保留一条严禁/禁止条款（如“严禁使用木屑…”或“不得超过…”）。
        all_forbidden = [
            cl for entry in qr["sop_citations"] for cl in entry.get("forbidden_clauses", [])
        ]
        self.assertGreaterEqual(len(all_forbidden), 1)
        merged = qr["merged_guidance"]
        self.assertIn("forbidden_steps", merged)
        self.assertIn("procedural_steps", merged)
        self.assertGreaterEqual(merged["forbidden_step_count"], 1)

    def test_withdrawn_sop_never_recalled_even_after_window_expiry(self) -> None:
        """高危旧版撤回后召回资格永久失效，停用期满也不能重回候选或答复。"""
        # 窗口内不召回。
        _, qr_in = self._http(
            "POST",
            "/api/v1/guidance",
            {'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'user_id': 'lab-officer-01'},
        )
        self.assertNotIn("HZR-1404", [c["sop_id"] for c in qr_in["sop_citations"]])
        # 限制窗 win_end=2027-01-01 已过；授予覆盖该时点的授权后仍不得复活。
        self._http(
            "POST",
            "/api/v1/grants",
            {"user_id": "future-officer", "tenant": "chem_safety", "role": "officer",
             "win_start": "2027-01-01T00:00:00Z", "win_end": "2028-01-01T00:00:00Z",
             "revoked": False, "at": "2027-02-01T00:00:00Z"},
        )
        _, qr_after = self._http(
            "POST",
            "/api/v1/guidance",
            {'text': '双氧水漏液处理 围堰', 'at': '2027-02-01T00:00:00Z', 'user_id': 'future-officer'},
        )
        self.assertNotIn("HZR-1404", [c["sop_id"] for c in qr_after["sop_citations"]])
        block_reasons = {b["sop_id"]: b["reason_code"] for b in qr_after["visibility"]["blocked"]}
        self.assertEqual(block_reasons.get("HZR-1404"), "SOP_WITHDRAWN_HAZARDOUS")
        # 普通规程在该时点仍正常可见。
        self.assertIn("HZR-1401", qr_after["visibility"]["visible_ids"])

    def test_archetype_specific_flow(self) -> None:
        if "dialog_rag" == "experiment":
            late_q = dict({'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']})
            late_q["at"] = "2026-12-02T20:00:00Z"
            st, qr = self._http("POST", "/api/v1/guidance", late_q)
            self.assertEqual(st, 200)
            self.assertTrue(qr["breaker_tripped"])
            self.assertEqual(qr["experiment_arm"], "control")
        elif "dialog_rag" == "dialog_rag":
            revoked_q = dict({'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']})
            revoked_q["user_id"] = "guest-expired"
            st, qr = self._http("POST", "/api/v1/guidance", revoked_q)
            self.assertEqual(st, 200)
            self.assertEqual(len(qr["sop_citations"]), 0)
            self.assertTrue(bool(qr["grounded_answer"]))
        else:
            st, ed = self._http("GET", "/api/v1/editions")
            self.assertEqual(st, 200)
            self.assertEqual(ed["editions"]["lexicon"], 1)

    def test_reopen_store_persists_editions_and_receipts(self) -> None:
        st, qr = self._http("POST", "/api/v1/guidance", {'text': '双氧水漏液处理 围堰', 'at': '2026-12-02T10:00:00Z', 'zone': '氧化剂类', 'user_id': 'lab-officer-01', 'history': ['氧化剂暂存柜怎么防漏']})
        self.assertEqual(st, 200)
        rid = qr["receipt"]["receipt_id"]
        reopened = LabSafetyLedger(self.db_path)
        try:
            pipe2 = HazardQaPipeline(reopened)
            chk = pipe2.verify_hzr_receipt(rid)
            self.assertTrue(chk["valid"])
        finally:
            reopened.close()

    def test_http_bad_request_and_not_found_handled(self) -> None:
        st404, _ = self._http("GET", "/api/v1/does-not-exist")
        self.assertEqual(st404, 404)
        st400, _ = self._http("POST", "/api/v1/catalog/stage", {"batch_id": "bad", "rows": "not-a-list"})
        self.assertEqual(st400, 400)


if __name__ == "__main__":
    unittest.main()
