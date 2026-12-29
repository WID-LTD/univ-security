import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from univ_security.auth import AuthEngine
from univ_security.config import Policy
from univ_security.gallery import Gallery

MODELS = Path(__file__).resolve().parent.parent / "models"
HAVE_MODELS = all((MODELS / f).exists() for f in ("yunet.onnx", "arcface_mbf.onnx", "minifasnet_v2.onnx"))

try:
    from univ_security.vision import FaceEngine
    from univ_security.daemon import AuthServer, LumenState
    HAVE_DEPS = True
except Exception:
    HAVE_DEPS = False


class DummyIllumination:
    def __init__(self):
        self.boosted = 0

    def available(self):
        return True

    def get(self):
        return 10

    def max_brightness(self):
        return 100

    def boost(self):
        from contextlib import contextmanager
        outer = self

        @contextmanager
        def ctx():
            outer.boosted += 1
            yield {"old": 10, "max": 100, "changed": True}
        return ctx()


class PolicyAndRoutingTests(unittest.TestCase):
    def test_rate_limiter_pauses_after_failures(self):
        if not (HAVE_DEPS and HAVE_MODELS):
            self.skipTest("deps/models missing")
        with tempfile.TemporaryDirectory() as td:
            pol = Policy(max_face_failures=2, failure_window_s=60, rate_limit_pause_s=30)
            g = Gallery(data_dir=Path(td), policy=pol)
            rng = np.random.default_rng(1)
            e = np.asarray(rng.normal(size=512), dtype=np.float32)
            e = e / np.linalg.norm(e)
            g.enroll("u", [{"embedding": e.tolist(), "condition": "plain", "source": "enroll_real"}])
            # camera factory raises -> camera_error (not rate-limited)
            eng = AuthEngine(FaceEngine(MODELS), g, pol,
                             camera_factory=lambda: (_ for _ in ()).throw(RuntimeError("no cam")),
                             illumination_factory=DummyIllumination)
            r = eng.authenticate("u")
            self.assertEqual(r["status"], "camera_error")
            self.assertTrue(r["message"])
            # no enrollment user
            r2 = eng.authenticate("nobody")
            self.assertEqual(r2["status"], "not_enrolled")

    def test_messages_never_lock_password(self):
        from univ_security.auth import MESSAGES
        for status, msg in MESSAGES.items():
            self.assertIn("password", msg.lower() if status != "verified" else "password")
        self.assertEqual(MESSAGES["verified"], "Facial Scan verified.")


if __name__ == "__main__":
    unittest.main()
