# Third-Party Notices

UNIV SECURITY uses the following third-party components and pretrained models.
Model weights are **not** redistributed in this repository; `models/README.md` lists
provenance and SHA-256 hashes.

| Component | Use | License / terms |
|---|---|---|
| YuNet (`face_detection_yunet_2023mar.onnx`) — OpenCV Zoo | Face detection + 5 landmarks | MIT (code) / OpenCV Zoo terms; see repo `opencv/opencv_zoo` |
| ArcFace `w600k_mbf.onnx` — InsightFace `buffalo_sc` pack | 512-d face embeddings | InsightFace code MIT; pretrained model packs are provided for **academic / non-commercial research** — verify before redistribution or commercial use |
| MiniFASNet-V2 (`2.7_80x80_MiniFASNetV2.onnx`) — Silent-Face-Anti-Spoofing (MiniVision AI) | Passive face anti-spoofing | Upstream repository license (Apache-2.0); verify before redistribution |
| `fprintd` / `libfprint` | Fingerprint authentication | LGPL-2.1+ |
| `libfprint-goodix-538d-git` (AUR) / `goodix-fp-dump` community | Goodix 538d TLS driver + sensor init | LGPL-2.1+; experimental, sensor TLS pairing reset |
| OpenCV, ONNX Runtime, NumPy, Pillow, PyQt6 | Runtime libraries | Apache-2.0 / MIT / PSF / GPL-compatible Qt bindings (PyQt6 GPL-3.0 or commercial; Qt6 LGPL-3.0) |

References:

- ArcFace: Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
- AdaFace: Kim, Jain & Liu, *AdaFace: Quality Adaptive Margin for Face Recognition*, CVPR 2022, arXiv:2204.00964.
- Silent-Face-Anti-Spoofing: MiniVision AI, https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- SCIFI: Xie, Kuang & Wang, *Optics Express* 29(26):43938 (2021).
- FaceRevelio: Farrukh et al., MobiCom 2020.
- Ageing drift in binary face templates: arXiv:2510.21778 (2025).
