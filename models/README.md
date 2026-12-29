# Models

Model weights are not committed to git. Download them into this directory:

```bash
# 1) YuNet face detector (OpenCV Zoo, MIT)
curl -L -o models/yunet.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

# 2) ArcFace MobileFaceNet (InsightFace buffalo_sc, research use)
curl -L -o /tmp/buffalo_sc.zip \
  https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip
unzip -j /tmp/buffalo_sc.zip w600k_mbf.onnx -d /tmp/buffalo_sc
cp /tmp/buffalo_sc/w600k_mbf.onnx models/arcface_mbf.onnx

# 3) MiniFASNet-V2 passive liveness (Silent-Face-Anti-Spoofing)
curl -L -o models/minifasnet_v2.onnx \
  https://media.githubusercontent.com/media/Philips-Sujith/Voice-Assisted-Bank-Kiosk/main/services/identity/models/2.7_80x80_MiniFASNetV2.onnx

# 4) Live dense 3D face mesh, 468 landmarks (MediaPipe Face Mesh ONNX export, Apache-2.0)
curl -L -o models/face_mesh.onnx \
  https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_mesh_Nx3x192x192.onnx
```

Expected SHA-256 (reference downloads):

| File | SHA-256 |
|---|---|
| `yunet.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `arcface_mbf.onnx` (w600k_mbf.onnx from buffalo_sc) | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| `minifasnet_v2.onnx` | `b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907` |
| `face_mesh.onnx` (192x192 RGB -> 468x3 + score) | `3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f` |
| `buffalo_sc.zip` (source archive) | `57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72` |

Run `sha256sum models/*.onnx` after download and pin the values here.
