import os
import stat
import tempfile
import unittest
from pathlib import Path

from univ_security.fingerprints import (FINGER_LABELS, FINGER_ORDER, HAND_LAYOUT,
                                        fingerprint_logs, finger_label, load_nicknames,
                                        parse_enrolled_fingers, remove_nickname,
                                        set_nickname)


class FingerprintHelperTests(unittest.TestCase):
    def test_ten_fingers_and_hand_layout(self):
        self.assertEqual(len(FINGER_ORDER), 10)
        self.assertEqual(len(set(FINGER_ORDER)), 10)
        self.assertEqual(set(FINGER_LABELS), set(FINGER_ORDER))
        layout = [f for _side, _title, fingers in HAND_LAYOUT for f in fingers]
        self.assertEqual(len(layout), 10)
        self.assertEqual(set(layout), set(FINGER_ORDER))
        self.assertEqual(finger_label("left-index-finger"), "Left index finger")

    def test_parse_enrolled_fingers_orders_and_dedupes(self):
        out = (
            "found 1 devices\n"
            "Fingerprints for user u on Goodix:\n"
            " - #0: right-index-finger\n"
            " - #1: left-thumb\n"
            " - #2: right-index-finger\n"
        )
        self.assertEqual(parse_enrolled_fingers(out),
                         ["right-index-finger", "left-thumb"])
        self.assertEqual(parse_enrolled_fingers("No fingerprints enrolled"), [])

    def test_nicknames_are_private_and_clearable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fingerprints.json"
            nicks = set_nickname("right-index-finger", "  Main\nfinger  ", path)
            self.assertEqual(nicks["right-index-finger"], "Main finger")
            self.assertEqual(load_nicknames(path)["right-index-finger"], "Main finger")
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            # empty clears the nickname
            nicks = set_nickname("right-index-finger", "", path)
            self.assertNotIn("right-index-finger", nicks)
            set_nickname("left-thumb", "Left", path)
            nicks = remove_nickname("left-thumb", path)
            self.assertEqual(nicks, {})
            # invalid finger names are ignored
            self.assertEqual(set_nickname("not-a-finger", "Nope", path), {})

    def test_log_panel_compresses_noise_but_keeps_login_lines(self):
        lines = [
            "2026-12-29T21:00:00+01:00 host fprintd[1]: Receive data error: Device has not been opened",
            "2026-12-29T21:00:01+01:00 host fprintd[1]: Receive data error: Device has not been opened",
            "2026-12-29T21:00:02+01:00 host fprintd[1]: Receive data error: Device has not been opened",
            "2026-12-29T21:01:00+01:00 host kscreenlocker_greet[2]: pam_fprintd(kde-fingerprint:auth): verified",
            "2026-12-29T21:02:00+01:00 host unrelated[3]: something else",
        ]
        def runner(_cmd, timeout=8):
            return 0, "\n".join(lines)
        out = fingerprint_logs(limit=100, runner=runner)
        self.assertEqual(len(out), 2)
        self.assertIn("[x3]", out[0])
        self.assertIn("pam_fprintd", out[1])
        self.assertFalse(any("unrelated" in x for x in out))

    def test_empty_log_fallback(self):
        def runner(_cmd, timeout=8):
            return 1, ""
        out = fingerprint_logs(limit=10, runner=runner)
        self.assertEqual(len(out), 1)
        self.assertIn("No fingerprint login log", out[0])


if __name__ == "__main__":
    unittest.main()
