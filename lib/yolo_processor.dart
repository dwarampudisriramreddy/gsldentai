import 'dart:math';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;

const List<String> kModelClassNames = [
  'oc_11','oc_12','oc_13','oc_14','oc_15','oc_16','oc_17','oc_18',
  'oc_21','oc_22','oc_23','oc_24','oc_25','oc_26','oc_27','oc_28',
  'oc_31','oc_32','oc_33','oc_34','oc_35','oc_36','oc_37','oc_38',
  'oc_41','oc_42','oc_43','oc_44','oc_45','oc_46','oc_47','oc_48',
  'fa_11','fa_12','fa_13','fa_14','fa_15','fa_16','fa_17','fa_18',
  'fa_21','fa_22','fa_23','fa_24','fa_25','fa_26','fa_27','fa_28',
  'fa_31','fa_32','fa_33','fa_34','fa_35','fa_36','fa_37','fa_38',
  'fa_41','fa_42','fa_43','fa_44','fa_45','fa_46','fa_47','fa_48',
  'or_11','or_12','or_13','or_14','or_15','or_16','or_17','or_18',
  'or_21','or_22','or_23','or_24','or_25','or_26','or_27','or_28',
  'or_31','or_32','or_33','or_34','or_35','or_36','or_37','or_38',
  'or_41','or_42','or_43','or_44','or_45','or_46','or_47','or_48',
];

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

  String get label => classId >= 0 && classId < kModelClassNames.length
      ? kModelClassNames[classId]
      : 'Class $classId';
}

class YoloProcessor {
  YoloProcessor({
    required this.session,
    this.inputSize = 640,
    this.confidenceThreshold = 0.25,
    this.iouThreshold = 0.45,
  });

  final OrtSession session;
  final int inputSize;
  double confidenceThreshold;
  double iouThreshold;

  late final String _inputName;
  late final String _outputName;
  late final bool _nhwc;
  late final int _inputHeight;
  late final int _inputWidth;

  Future<void> init() async {
    final inputs = await session.getInputInfo();
    final outputs = await session.getOutputInfo();
    _inputName = inputs.isNotEmpty ? inputs.first['name'] as String : 'images';
    _outputName = outputs.isNotEmpty ? outputs.first['name'] as String : 'output0';

    final rawShape = inputs.isNotEmpty ? inputs.first['shape'] : null;
    final dims = rawShape is List
        ? rawShape.map((v) => (v as num).toInt()).toList()
        : <int>[];
    if (dims.length == 4) {
      _nhwc = dims[3] == 3 && dims[1] != 3;
      _inputHeight = _positiveDimension(dims[_nhwc ? 1 : 2], inputSize);
      _inputWidth = _positiveDimension(dims[_nhwc ? 2 : 3], inputSize);
    } else {
      _nhwc = false;
      _inputHeight = inputSize;
      _inputWidth = inputSize;
    }
  }

  Future<List<Detection>> processCameraImage(CameraImage image) async {
    if (image.width <= 0 || image.height <= 0) return const [];
    final rgb = _convertCameraImage(image);
    if (rgb == null) return const [];

    final r = min(_inputWidth / image.width, _inputHeight / image.height);
    final nw = max(1, (image.width * r).round());
    final nh = max(1, (image.height * r).round());
    final dx = (_inputWidth - nw) / 2.0;
    final dy = (_inputHeight - nh) / 2.0;

    final resized = img.copyResize(
      rgb,
      width: nw,
      height: nh,
      interpolation: img.Interpolation.linear,
    );
    final input = _imageToTensor(resized, dx, dy);
    final dims = _nhwc
        ? [1, _inputHeight, _inputWidth, 3]
        : [1, 3, _inputHeight, _inputWidth];

    final inputTensor = await OrtValue.fromList(input, dims);
    final outputs = await session.run({_inputName: inputTensor});
    final outputTensor = outputs[_outputName] ?? outputs.values.first;
    final flat = await outputTensor.asFlattenedList();
    final shape = outputTensor.shape;

    await inputTensor.dispose();
    for (final t in outputs.values) {
      await t.dispose();
    }

    return _postprocess(flat, shape, r, dx, dy, image.width, image.height);
  }

  int _positiveDimension(int value, int fallback) => value > 0 ? value : fallback;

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
        final r = (yf + 1.402 * vf).round().clamp(0, 255);
        final g = (yf - 0.344136 * uf - 0.714136 * vf).round().clamp(0, 255);
        final b = (yf + 1.772 * uf).round().clamp(0, 255);
        out.setPixelRgba(x, y, r, g, b, 255);
      }
    }
    return out;
  }

  Float32List _imageToTensor(img.Image image, double dx, double dy) {
    final area = _inputWidth * _inputHeight;
    final floats = Float32List(area * 3);
    const fill = 114 / 255;

    if (_nhwc) {
      for (int i = 0; i < area; i++) {
        final o = i * 3;
        floats[o] = fill;
        floats[o + 1] = fill;
        floats[o + 2] = fill;
      }
    } else {
      floats.fillRange(0, area, fill);
      floats.fillRange(area, 2 * area, fill);
      floats.fillRange(2 * area, 3 * area, fill);
    }

    final offsetX = dx.round();
    final offsetY = dy.round();
    for (int y = 0; y < image.height; y++) {
      final ty = offsetY + y;
      if (ty < 0 || ty >= _inputHeight) continue;
      for (int x = 0; x < image.width; x++) {
        final tx = offsetX + x;
        if (tx < 0 || tx >= _inputWidth) continue;
        final pixel = image.getPixel(x, y);
        final idx = ty * _inputWidth + tx;
        if (_nhwc) {
          final o = idx * 3;
          floats[o] = pixel.r / 255.0;
          floats[o + 1] = pixel.g / 255.0;
          floats[o + 2] = pixel.b / 255.0;
        } else {
          floats[idx] = pixel.r / 255.0;
          floats[area + idx] = pixel.g / 255.0;
          floats[2 * area + idx] = pixel.b / 255.0;
        }
      }
    }
    return floats;
  }

  List<Detection> _postprocess(
    List<dynamic> flat,
    List<int> shape,
    double r,
    double dx,
    double dy,
    int srcW,
    int srcH,
  ) {
    final dims = shape.where((v) => v > 0).toList();
    while (dims.length > 2 && dims[0] == 1) {
      dims.removeAt(0);
    }
    if (dims.length != 2 || flat.isEmpty) return const [];

    final values = Float32List(flat.length);
    for (int i = 0; i < flat.length; i++) {
      final v = flat[i];
      values[i] = v is num ? v.toDouble() : double.parse('$v');
    }

    final rows = dims[0];
    final cols = dims[1];
    final candidates = <Detection>[];

    if (cols == 6 || (cols == 7 && rows > cols)) {
      double mx = 0;
      for (int i = 0; i < min(rows, 50) * cols; i++) {
        mx = max(mx, values[i].abs());
      }
      final normalized = mx <= 2;
      for (int i = 0; i < rows; i++) {
        final o = i * cols;
        final score = values[o + 4];
        if (score < confidenceThreshold) continue;
        var x1 = values[o];
        var y1 = values[o + 1];
        var x2 = values[o + 2];
        var y2 = values[o + 3];
        if (normalized) {
          x1 *= _inputWidth;
          x2 *= _inputWidth;
          y1 *= _inputHeight;
          y2 *= _inputHeight;
        }
        candidates.add(_unmap(x1, y1, x2, y2, score, values[o + 5].round(),
            r, dx, dy, srcW, srcH));
      }
      return candidates;
    }

    final transposed = rows < cols;
    final attrs = transposed ? rows : cols;
    final count = transposed ? cols : rows;
    if (attrs < 5 || count <= 0) return const [];

    final hasObjectness = attrs == 5 + kModelClassNames.length
        ? true
        : attrs == 4 + kModelClassNames.length
            ? false
            : !transposed;
    final numClasses = attrs - (hasObjectness ? 5 : 4);
    if (numClasses <= 0) return const [];

    double val(int n, int a) =>
        transposed ? values[a * count + n] : values[n * attrs + a];

    double mx = 0;
    for (int n = 0; n < min(count, 200); n++) {
      for (int a = 0; a < 4; a++) {
        mx = max(mx, val(n, a));
      }
    }
    final scaleX = mx <= 2 ? _inputWidth.toDouble() : 1.0;
    final scaleY = mx <= 2 ? _inputHeight.toDouble() : 1.0;
    final first = hasObjectness ? 5 : 4;

    for (int n = 0; n < count; n++) {
      var bestScore = 0.0;
      var bestClass = -1;
      for (int c = 0; c < numClasses; c++) {
        final s = val(n, first + c);
        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
        }
      }
      if (hasObjectness) bestScore *= val(n, 4);
      if (bestScore < confidenceThreshold || bestClass < 0) continue;

      final cx = val(n, 0) * scaleX;
      final cy = val(n, 1) * scaleY;
      final w = val(n, 2) * scaleX;
      final h = val(n, 3) * scaleY;
      candidates.add(_unmap(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
          bestScore, bestClass, r, dx, dy, srcW, srcH));
    }
    return _nms(candidates);
  }

  Detection _unmap(
    double x1,
    double y1,
    double x2,
    double y2,
    double score,
    int classId,
    double r,
    double dx,
    double dy,
    int srcW,
    int srcH,
  ) {
    return Detection(
      x1: ((x1 - dx) / r).clamp(0.0, srcW.toDouble()),
      y1: ((y1 - dy) / r).clamp(0.0, srcH.toDouble()),
      x2: ((x2 - dx) / r).clamp(0.0, srcW.toDouble()),
      y2: ((y2 - dy) / r).clamp(0.0, srcH.toDouble()),
      score: score,
      classId: classId,
    );
  }

  List<Detection> _nms(List<Detection> dets) {
    dets.sort((a, b) => b.score.compareTo(a.score));
    final keep = <Detection>[];
    for (final c in dets) {
      var ok = true;
      for (final k in keep) {
        if (k.classId == c.classId && _iou(k, c) > iouThreshold) {
          ok = false;
          break;
        }
      }
      if (ok) keep.add(c);
    }
    return keep;
  }

  double _iou(Detection a, Detection b) {
    final ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1));
    final iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1));
    final inter = ix * iy;
    final areaA = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1);
    final areaB = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1);
    final union = areaA + areaB - inter;
    return union <= 0 ? 0 : inter / union;
  }
}
