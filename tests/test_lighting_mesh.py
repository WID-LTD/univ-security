import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from univ_security.crypto import PacketCryptoError, TemplateCipher
from univ_security.gallery import Gallery
from univ_security.light_edit import normalize_color_cast
from univ_security.mesh import canonicalize_mesh, mesh_distance


class LightClassificationTests(unittest.TestCase):
    def test_dim_coloured_scene_with_specular_highlight_is_not_glare(self):
        try:
            from univ_security.lab import classify_light
        except Exception:
            self.skipTest("PyQt6 not available")
        st = {"mean": 104.0, "center": 86.0, "p95": 142.0, "clipped": 0.0289}
        self.assertEqual(classify_light(st), "normal")

    def test_true_glare_and_backlit_still_detected(self):
        try:
            from univ_security.lab import classify_light
        except Exception:
            self.skipTest("PyQt6 not available")
        self.assertEqual(classify_light({"mean": 230, "center": 210, "p95": 255, "clipped": 0.20}), "glare")
        self.assertEqual(classify_light({"mean": 190, "center": 60, "p95": 255, "clipped": 0.12}), "backlit")
        self.assertEqual(classify_light({"mean": 35, "center": 30, "p95": 48, "clipped": 0.0}), "dark")


class ColorNormalizationTests(unittest.TestCase):
    @staticmethod
    def _skin_patch():
        # Warm synthetic skin patch with highlights and texture (BGR).
        rng = np.random.default_rng(3)
        patch = np.full((112, 112, 3), (110, 135, 170), dtype=np.float32)
        patch += rng.normal(0, 8, patch.shape)
        yy, xx = np.mgrid[0:112, 0:112]
        patch += (20 * np.exp(-((xx - 56) ** 2 + (yy - 50) ** 2) / 500.0))[..., None]
        return np.clip(patch, 0, 255).astype(np.uint8)

    def test_strong_red_cast_is_pulled_toward_neutral(self):
        src = self._skin_patch()
        cast = np.clip(src.astype(np.float32) * np.array([0.55, 0.6, 1.45])[None, None, :], 0, 255).astype(np.uint8)
        out, info = normalize_color_cast(cast, strength=0.9)
        self.assertTrue(info["applied"])
        before = cast[10:100, 10:100].reshape(-1, 3).mean(axis=0)
        after = out[10:100, 10:100].reshape(-1, 3).mean(axis=0)
        ratio_before = float(before.max() / max(before.min(), 1.0))
        ratio_after = float(after.max() / max(after.min(), 1.0))
        self.assertLess(ratio_after, ratio_before)
        self.assertGreater(ratio_after, 1.0)

    def test_neutral_patch_is_left_alone(self):
        rng = np.random.default_rng(4)
        g = np.clip(130 + rng.normal(0, 6, (112, 112)), 0, 255).astype(np.uint8)
        src = np.dstack([g, g, g])
        out, info = normalize_color_cast(src, strength=0.9)
        self.assertFalse(info["applied"])
        self.assertTrue(np.array_equal(out, src))

    def test_warm_skin_correction_is_soft(self):
        src = self._skin_patch()
        _out, info = normalize_color_cast(src, strength=0.9)
        if info["applied"]:
            self.assertLess(info["strength"], 0.75)
            # gains stay well bounded; raw view is still kept separately for matching
            self.assertTrue(all(0.55 <= g <= 1.6 for g in info["gain_bgr"]))


class MeshCanonicalTests(unittest.TestCase):
    @staticmethod
    def _fake_mesh(seed=1):
        rng = np.random.default_rng(seed)
        pts = np.zeros((468, 3), dtype=np.float32)
        t = np.linspace(-1, 1, 468)
        pts[:, 0] = 80 * np.cos(t) + rng.normal(0, 4, 468)
        pts[:, 1] = 110 * np.sin(t) + rng.normal(0, 4, 468)
        pts[:, 2] = 25 * np.sin(3 * t)
        pts[33] = [100.0, 100.0, 0.0]
        pts[263] = [160.0, 100.0, 0.0]
        return pts

    def test_canonical_mesh_is_translation_rotation_scale_invariant(self):
        pts = self._fake_mesh()
        base = canonicalize_mesh(pts)
        rot = np.array([[np.cos(0.3), -np.sin(0.3), 0], [np.sin(0.3), np.cos(0.3), 0], [0, 0, 1]])
        moved = (pts @ rot.T) * 2.5 + np.array([300.0, -80.0, 15.0])
        self.assertLess(mesh_distance(base, canonicalize_mesh(moved)), 1e-4)

    def test_different_shape_has_clear_distance(self):
        a = canonicalize_mesh(self._fake_mesh(1))
        b = canonicalize_mesh(self._fake_mesh(2))
        self.assertGreater(mesh_distance(a, b), 0.08)


class EncryptedPacketTests(unittest.TestCase):
    def test_cipher_roundtrip_and_tamper_failure(self):
        with tempfile.TemporaryDirectory() as td:
            c = TemplateCipher(Path(td) / "keys" / "template.key")
            env = c.encrypt({"hello": "world", "mesh": [1, 2, 3]}, aad=b"alice")
            self.assertEqual(c.decrypt(env, aad=b"alice")["hello"], "world")
            env["ciphertext"] = env["ciphertext"][:-4] + "AAAA"
            with self.assertRaises(PacketCryptoError):
                c.decrypt(env, aad=b"alice")
            with self.assertRaises(PacketCryptoError):
                c.decrypt(c.encrypt({"x": 1}, aad=b"alice"), aad=b"bob")

    def test_gallery_mesh_packet_is_encrypted_and_removed_on_delete(self):
        with tempfile.TemporaryDirectory() as td:
            g = Gallery(data_dir=Path(td))
            rng = np.random.default_rng(5)
            emb = rng.normal(size=512).astype(np.float32)
            emb /= np.linalg.norm(emb)
            g.enroll("alice", [{"embedding": emb.tolist(), "condition": "plain",
                                "source": "enroll_real", "geometry": [0.1] * 8}])
            mesh = canonicalize_mesh(MeshCanonicalTests._fake_mesh(1))
            texture = [0.25] * 288
            meta = g.attach_mesh_packet("alice", [mesh], textures=[texture])
            self.assertEqual(meta["count"], 1)
            self.assertEqual(meta["textures"], 1)
            pkt = g.mesh_path("alice")
            self.assertTrue(pkt.exists())
            raw = pkt.read_text()
            self.assertNotIn('"mesh":[[', raw)  # payload is ciphertext, not plaintext JSON
            self.assertNotIn("0.25,0.25", raw)
            self.assertEqual(len(g.load_mesh_packet("alice")), 1)
            self.assertEqual(len(g.load_texture_packet("alice")), 1)
            self.assertEqual(len(g.load_texture_packet("alice")[0]), 288)
            self.assertEqual(g.geometry_anchor_count("alice"), 1)
            self.assertTrue(g.mesh_metadata("alice")["present"])
            self.assertTrue(g.delete("alice"))
            self.assertFalse(pkt.exists())


if __name__ == "__main__":
    unittest.main()
