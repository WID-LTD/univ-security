import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from univ_security.config import Policy
from univ_security.gallery import Gallery, GalleryError


def unit(v, dim=512):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.policy = Policy(adaptive_interval_hours=0.0, max_adaptive_slots=3)
        self.g = Gallery(data_dir=Path(self.tmp.name), policy=self.policy)
        rng = np.random.default_rng(7)
        self.a = unit(rng.normal(size=512))
        self.b = unit(rng.normal(size=512))
        # a close variant of a (same identity in this synthetic test)
        self.a2 = unit(self.a + 0.005 * rng.normal(size=512))
        self.g.enroll("alice", [{"embedding": self.a.tolist(), "condition": "plain", "source": "enroll_real"}])
        self.gal = self.g.load("alice")

    def tearDown(self):
        self.tmp.cleanup()

    def test_enroll_and_match(self):
        self.assertGreater(self.g.match(self.gal, self.a2)["sim"], 0.9)
        self.assertLess(self.g.match(self.gal, self.b)["sim"], 0.3)
        self.assertEqual(self.g.match(self.gal, self.a2)["source"], "anchors")

    def test_invalid_username_rejected(self):
        for bad in ("../etc", "a/b", "", "x" * 100, "bad user"):
            with self.assertRaises(GalleryError):
                self.g.user_path(bad)

    def test_adaptive_update_and_slots(self):
        m = self.g.match(self.gal, self.a2)
        ok, reason = self.g.maybe_adapt("alice", self.gal, self.a2, m, now=1000.0)
        self.assertTrue(ok, reason)
        self.assertEqual(len(self.gal["adaptive"]), 1)
        # second update within same timestamp is blocked by time gate (interval 0 => allowed, use nonzero policy)
        g2 = Gallery(data_dir=Path(self.tmp.name), policy=Policy(adaptive_interval_hours=12, max_adaptive_slots=2))
        gal = g2.load("alice")
        gal["last_adaptive_ts"] = None
        gal["adaptive"] = []
        ok, reason = g2.maybe_adapt("alice", gal, self.a2, g2.match(gal, self.a2), now=1000.0)
        self.assertTrue(ok, reason)
        ok, reason = g2.maybe_adapt("alice", gal, self.a2, g2.match(gal, self.a2), now=1001.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "time_gate")

    def test_drift_guard_blocks_distant_update(self):
        m = self.g.match(self.gal, self.b)
        ok, reason = self.g.maybe_adapt("alice", self.gal, self.b, m, now=1000.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "confidence_too_low")

    def test_adaptive_cap(self):
        g = Gallery(data_dir=Path(self.tmp.name), policy=Policy(adaptive_interval_hours=0.0, max_adaptive_slots=2))
        gal = g.load("alice")
        for i in range(4):
            v = unit(self.a + 0.05 * np.random.default_rng(i).normal(size=512))
            g.maybe_adapt("alice", gal, v, g.match(gal, v), now=1000.0 + i)
        self.assertLessEqual(len(gal["adaptive"]), 2)

    def test_audit_hash_chain(self):
        self.g.enroll("alice", [{"embedding": self.a2.tolist(), "condition": "glasses", "source": "enroll_real"}], append=True)
        lines = self.g.audit_path.read_text().strip().splitlines()
        self.assertGreaterEqual(len(lines), 2)
        prev = "GENESIS"
        for line in lines:
            rec = json.loads(line)
            self.assertEqual(rec["prev"], prev)
            body = {k: v for k, v in rec.items() if k != "hash"}
            import hashlib
            expected = hashlib.sha256((prev + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()
            self.assertEqual(rec["hash"], expected)
            prev = rec["hash"]

    def test_empty_enroll_raises(self):
        with self.assertRaises(GalleryError):
            self.g.enroll("bob", [])


if __name__ == "__main__":
    unittest.main()
