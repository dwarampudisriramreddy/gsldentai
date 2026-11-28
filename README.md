# Live ONNX Detection (Flutter)

Flutter Android app that runs `multiview96_640.onnx` for live camera detection using `flutter_onnxruntime`.

## What it does

- Loads `assets/models/multiview96_640.onnx` via `flutter_onnxruntime`
- Requests camera permission and opens live camera preview
- Runs ONNX inference on camera frames and draws detection boxes aligned to the full-screen preview (CameraX stream frames are already display-rotated)
- Uses HTML viewer-style letterbox preprocessing, YOLO output auto-detection, and per-class NMS
- Switchable execution mode in the panel: `Auto`, `GPU (NNAPI)`, `CPU (XNNPACK)`; the requested EP chain and available EPs are shown
- ONNX Runtime reports available providers, not which delegate actually ran; NNAPI may fall back to CPU/GPU/DSP internally

## Model

Current model I/O (inspected from the bundled ONNX):

- Input: `images` `[1, 3, 640, 640]` float32
- Output: `output0` `[1, 100, 8400]` float32 (YOLOv8-style: 4 box + 96 class scores)

## Build APK

```bash
cd /home/sri/gsldentai/live_detection_app
flutter pub get
flutter build apk --release
```

APK output: `build/app/outputs/flutter-apk/app-release.apk`

## Android notes

- `android/app/proguard-rules.pro` keeps ONNX Runtime classes.
- `minSdk` set to 24 for camera/plugin compatibility.
- If NNAPI is unavailable on a device, session falls back to XNNPACK/CPU.
# gsldentai
# gsldentai
# gsldentai
