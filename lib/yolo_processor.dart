import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

class Detection {
  Detection({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.score,
    required this.classId,
  });

  final double x1;
  final double y1;
  final double x2;
  final double y2;
  final double score;
  final int classId;

  String get label => 'Class $classId';
}

class YoloProcessor {
  YoloProcessor({
    required this.session,
    this.inputSize = 640,
    this.confidenceThreshold = 0.35,
    this.iouThreshold = 0.45,
  });

  final OrtSession session;
  final int inputSize;
  final double confidenceThreshold;
  final double iouThreshold;

  late final String _inputName;
  late final String _outputName;

  Future<void> init() async {
    final inputs = await session.getInputInfo();
    final outputs = await session.getOutputInfo();
    _inputName = inputs.isNotEmpty ? inputs.first['name'] as String : 'images';
    _outputName = outputs.isNotEmpty ? outputs.first['name'] as String : 'output0';
  }

  Future<List<Detection>> processCameraImage(CameraImage image) async {
    final rgb = _convertCameraImage(image);
    if (rgb == null) return const [];
    final resized = img.copyResize(rgb, width: inputSize, height: inputSize,
        interpolation: img.Interpolation.linear);
    final input = _imageToTensor(resized);

    final inputTensor = await OrtValue.fromList(input, [1, 3, inputSize, inputSize]);
    final outputs = await session.run({_inputName: inputTensor});
    final outputTensor = outputs[_outputName] ?? outputs.values.first;
    final flat = await outputTensor.asFlattenedList();
    final shape = outputTensor.shape;

    await inputTensor.dispose();
    for (final t in outputs.values) {
      await t.dispose();
    }

    return _postprocess(flat, shape, image.width, image.height);
  }

  img.Image? _convertCameraImage(CameraImage image) {
    try {
      if (image.format.group == ImageFormatGroup.bgra8888) {
        return img.Image.fromBytes(
          width: image.width,
          height: image.height,
          bytes: image.planes[0].bytes.buffer,
          order: img.ChannelOrder.bgra,
        );
      }
      if (image.format.group == ImageFormatGroup.yuv420) {
        return _yuv420ToImage(image);
      }
      // Fallback: try first plane as RGBA/BGRA-like
      return img.Image.fromBytes(
        width: image.width,
        height: image.height,
        bytes: image.planes[0].bytes.buffer,
        order: img.ChannelOrder.bgra,
        numChannels: 4,
      );
    } catch (_) {
      return null;
    }
  }

  img.Image _yuv420ToImage(CameraImage image) {
    final width = image.width;
    final height = image.height;
    final out = img.Image(width: width, height: height);
    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final yRowStride = yPlane.bytesPerRow;
    final uvRowStride = uPlane.bytesPerRow;
    final uvPixelStride = uPlane.bytesPerPixel ?? 1;

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final yIndex = y * yRowStride + x;
        final uvIndex = (y >> 1) * uvRowStride + (x >> 1) * uvPixelStride;
        final yf = yPlane.bytes[yIndex].toDouble();
        final uf = uPlane.bytes[uvIndex].toDouble() - 128;
        final vf = vPlane.bytes[uvIndex].toDouble() - 128;
        int r = (yf + 1.402 * vf).round().clamp(0, 255);
        int g = (yf - 0.344136 * uf - 0.714136 * vf).round().clamp(0, 255);
        int b = (yf + 1.772 * uf).round().clamp(0, 255);
        out.setPixelRgba(x, y, r, g, b, 255);
      }
    }
    return out;
  }

  Float32List _imageToTensor(img.Image image) {
    final size = inputSize * inputSize;
    final floats = Float32List(3 * size);
    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = image.getPixel(x, y);
        final idx = y * inputSize + x;
        floats[idx] = pixel.r / 255.0;
        floats[size + idx] = pixel.g / 255.0;
        floats[2 * size + idx] = pixel.b / 255.0;
      }
    }
    return floats;
  }

  List<Detection> _postprocess(
      List<dynamic> flat, List<int> shape, int srcW, int srcH) {
    if (shape.length != 3) return const [];
    final d1 = shape[1];
    final d2 = shape[2];
    // [1, channels, boxes] where channels = 4 + numClasses
    final channels = d1 < d2 ? d1 : d2;
    final boxes = d1 < d2 ? d2 : d1;
    final channelFirst = d1 < d2;
    final numClasses = channels - 4;
    if (numClasses <= 0) return const [];

    double val(int c, int b) {
      final idx = channelFirst ? c * boxes + b : b * channels + c;
      final v = flat[idx];
      return v is num ? v.toDouble() : double.parse('$v');
    }

    final candidates = <Detection>[];
    for (int b = 0; b < boxes; b++) {
      double bestScore = 0;
      int bestClass = -1;
      for (int c = 0; c < numClasses; c++) {
        final score = val(4 + c, b);
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }
      if (bestScore < confidenceThreshold) continue;

      final cx = val(0, b);
      final cy = val(1, b);
      final w = val(2, b);
      final h = val(3, b);
      // Output coords are in input image space (0..inputSize) for YOLOv8-style exports.
      final scaleX = srcW / inputSize;
      final scaleY = srcH / inputSize;
      final x1 = (cx - w / 2) * scaleX;
      final y1 = (cy - h / 2) * scaleY;
      final x2 = (cx + w / 2) * scaleX;
      final y2 = (cy + h / 2) * scaleY;
      candidates.add(Detection(
        x1: x1.clamp(0, srcW.toDouble()),
        y1: y1.clamp(0, srcH.toDouble()),
        x2: x2.clamp(0, srcW.toDouble()),
        y2: y2.clamp(0, srcH.toDouble()),
        score: bestScore,
        classId: bestClass,
      ));
    }

    return _nms(candidates);
  }

  List<Detection> _nms(List<Detection> dets) {
    dets.sort((a, b) => b.score.compareTo(a.score));
    final selected = <Detection>[];
    final suppressed = List<bool>.filled(dets.length, false);
    for (int i = 0; i < dets.length; i++) {
      if (suppressed[i]) continue;
      final a = dets[i];
      selected.add(a);
      for (int j = i + 1; j < dets.length; j++) {
        if (suppressed[j]) continue;
        if (_iou(a, dets[j]) > iouThreshold) suppressed[j] = true;
      }
    }
    return selected;
  }

  double _iou(Detection a, Detection b) {
    final ix1 = max(a.x1, b.x1);
    final iy1 = max(a.y1, b.y1);
    final ix2 = min(a.x2, b.x2);
    final iy2 = min(a.y2, b.y2);
    final inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1);
    if (inter <= 0) return 0;
    final areaA = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1);
    final areaB = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1);
    final union = areaA + areaB - inter;
    return union <= 0 ? 0 : inter / union;
  }
}
