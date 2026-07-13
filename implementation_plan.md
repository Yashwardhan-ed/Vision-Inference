# Implementation Plan: On-Device VLM Setup for Broad Device Compatibility

## Goal Description
The objective is to enable running a local Vision-Language Model (VLM) like **Gemma 4 E2B** or **Qwen 2.5-VL** on any mobile device (including the Samsung A35 / Exynos 1380) with fast inference times. 

Currently, the codebase uses the `cactus` package, which bundles a precompiled C++ engine (`libcactus.so`) compiled with strict `i8mm` (ARMv8.6-A Int8 Matrix Multiply) instruction requirements. Running this on ARMv8.2-A chipsets (like the Exynos 1380 on the A35) causes immediate SIGILL (Illegal Instruction) crashes, prompting the current restrictive CPU check.

We propose two primary routes to solve compatibility and speed up Gemma 4 E2B inference.

---

## Proposed Options

### Option A: Switch to `flutter_gemma` package (Recommended)
This approach replaces the `cactus` plugin with `flutter_gemma` and `flutter_gemma_litertlm` (powered by Google's official MediaPipe and LiteRT-LM engines).

*   **Broad Compatibility:** MediaPipe and LiteRT-LM are compiled for general `arm64-v8a` platforms. They run on any modern Android/iOS device (including the A35) by checking hardware extensions at runtime rather than crashing.
*   **Faster Inference:** By leveraging the official LiteRT GPU/NPU delegate (`PreferredBackend.gpu`), we can bypass CPU bottlenecks. Gemma 4 E2B (2.3B effective parameters) will process vision tokens and run inference substantially faster than the 20-second CPU baseline.
*   **Model Support:** It natively supports Gemma 4 E2B/E4B for multimodal text+image input. Note that Qwen models under `flutter_gemma` are primarily text-based, so Gemma 4 E2B is the ideal vision model here.

### Option B: Keep `cactus` and compile custom `libcactus.so`
If you prefer to keep the `cactus` architecture, we must bypass the compile-time `i8mm` constraint to support any device.
*   **Rebuilding from Source:** We would need to download the source of the `cactus` backend, set up Android NDK r27+, and build `libcactus.so` with `-DGGML_NO_LLAMAFILE=ON` and `-march=armv8.2-a` (stripping out the `i8mm` requirements).
*   **Downsides:** This process is highly complex, manual, hard to maintain across development environments, and runs on CPU-only (meaning it won't achieve the desired speedup).

---

## User Review Required

> [!IMPORTANT]
> - **We highly recommend Option A (switching to `flutter_gemma`).** It is Google's official on-device runtime, offers native GPU/NPU acceleration out of the box, and works on any ARM64 device without native C++ compilation headaches.
> - Please let us know if you prefer to proceed with **Option A** or if you have specific constraints requiring **Option B**.

---

## Proposed Changes (For Option A)

### 1. Flutter Dependencies
#### [MODIFY] [pubspec.yaml](file:///home/yashwardhan/Desktop/Percevia%20App/vision_moondream/pubspec.yaml)
- Add `flutter_gemma: ^1.2.0` (core package).
- Add `flutter_gemma_litertlm: ^1.2.0` (LiteRT engine support).
- Remove `cactus: ^1.3.0`.

### 2. Flutter UI & Model Loading
#### [MODIFY] [main.dart](file:///home/yashwardhan/Desktop/Percevia%20App/vision_moondream/lib/main.dart)
- Replace `checkCpuCompatibility` restriction. Since LiteRT handles compatibility internally, we can remove the blocking screen and simply initialize the model.
- Import `package:flutter_gemma/flutter_gemma.dart` and `package:flutter_gemma_litertlm/flutter_gemma_litertlm.dart`.
- Initialize `FlutterGemma` in `main()`:
  ```dart
  await FlutterGemma.initialize(
    inferenceEngines: [LiteRtLmEngine()],
  );
  ```
- Install and configure the Gemma 4 E2B model using:
  ```dart
  await FlutterGemma.installModel(modelType: ModelType.gemmaIt)
      .fromNetwork(modelUrl)
      .withProgress((progress) => updateProgress(progress))
      .install();
  ```
- Load the active model with GPU acceleration:
  ```dart
  final model = await FlutterGemma.getActiveModel(
    maxTokens: 512,
    preferredBackend: PreferredBackend.gpu,
    supportImage: true,
  );
  ```
- Send inference request using `Message.withImages(...)`.

---

## Verification Plan

### Automated Tests
- Build verification using:
  `flutter build apk --release`

### Manual Verification
1. Run `flutter run` on SM A356E (Samsung Galaxy A35).
2. Verify that the app starts successfully without showing the "Device Not Compatible" screen.
3. Download/install the Gemma 4 E2B model.
4. Capture an image and verify streaming inference completes with GPU acceleration enabled.
