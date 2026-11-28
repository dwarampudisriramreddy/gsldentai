import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'yolo_processor.dart';

enum _ExecutionMode { auto, gpu, cpu }

class DetectionPage extends StatefulWidget {
  const DetectionPage({super.key});

  @override
  State<DetectionPage> createState() => _DetectionPageState();
}

class _DetectionPageState extends State<DetectionPage> with WidgetsBindingObserver {
  CameraController? _camera;
  OrtSession? _session;
  YoloProcessor? _processor;
  List<CameraDescription> _cameras = const [];
  int _cameraIndex = 0;
  CameraDescription? _cameraDescription;
  bool _initializing = true;
  bool _detecting = false;
  bool _processingFrame = false;
  String? _error;
  String _provider = '...';
  String _available = '...';
  List<OrtProvider> _availableProviders = const [];
  _ExecutionMode _mode = _ExecutionMode.auto;
  bool _switchingProvider = false;
  List<Detection> _detections = [];
  double _fps = 0;
  int _frameCount = 0;
  DateTime _fpsWindow = DateTime.now();
  int _imageWidth = 1;
  int _imageHeight = 1;
  double _confThreshold = 0.25;
  double _iouThreshold = 0.45;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _init();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _stopDetection();
    _camera?.dispose();
    _session?.close();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final camera = _camera;
    if (camera == null || !camera.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      _stopDetection();
      camera.dispose();
      _camera = null;
    } else if (state == AppLifecycleState.resumed) {
      _initCamera();
    }
  }

  Future<void> _init() async {
    try {
      await _initModel(_mode);
      await _initCamera();
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    } finally {
      if (mounted) setState(() => _initializing = false);
    }
  }

  List<OrtProvider> _providerPreference(_ExecutionMode mode) {
    switch (mode) {
      case _ExecutionMode.gpu:
        return [OrtProvider.NNAPI];
      case _ExecutionMode.cpu:
        return [OrtProvider.XNNPACK];
      case _ExecutionMode.auto:
        return [OrtProvider.NNAPI, OrtProvider.XNNPACK];
    }
  }

  Future<void> _initModel(_ExecutionMode mode) async {
    final ort = OnnxRuntime();
    final available = await ort.getAvailableProviders();
    final preferred = _providerPreference(mode);
    final selected = preferred.where((p) => available.contains(p)).toList();
    if (!selected.contains(OrtProvider.CPU)) selected.add(OrtProvider.CPU);
    final options = OrtSessionOptions(
      providers: selected,
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    );

    OrtSession? session;
    var usedFallback = false;
    try {
      session = await ort.createSessionFromAsset(
        'assets/models/multiview96_640.onnx',
        options: options,
      );
    } catch (e) {
      if (selected.length == 1 && selected.first == OrtProvider.CPU) rethrow;
      usedFallback = true;
      session = await ort.createSessionFromAsset(
        'assets/models/multiview96_640.onnx',
        options: OrtSessionOptions(
          providers: [OrtProvider.CPU],
          intraOpNumThreads: 2,
          interOpNumThreads: 1,
        ),
      );
    }

    final processor = YoloProcessor(
      session: session,
      confidenceThreshold: _confThreshold,
      iouThreshold: _iouThreshold,
    );
    await processor.init();
    final old = _session;
    _session = session;
    _processor = processor;
    await old?.close();
    _availableProviders = available;
    _available = available.map((p) => p.name).join(', ');
    _provider = '${selected.map((p) => p.name).join(' > ')}'
        '${usedFallback ? ' (CPU fallback)' : ''}';
    if (mounted) setState(() {});
  }

  Future<void> _changeMode(_ExecutionMode mode) async {
    if (mode == _mode || _switchingProvider) return;
    final wasDetecting = _detecting;
    if (mounted) setState(() => _switchingProvider = true);
    _stopDetection();
    try {
      await _initModel(mode);
      _mode = mode;
      if (mounted) setState(() => _error = null);
    } catch (e) {
      if (mounted) setState(() => _error = 'Provider switch failed: $e');
    } finally {
      if (mounted) setState(() => _switchingProvider = false);
      if (wasDetecting && mounted && _error == null) _startDetection();
    }
  }

  Future<void> _initCamera([int? index]) async {
    _cameras = await availableCameras();
    if (_cameras.isEmpty) throw Exception('No camera found');
    final nextIndex = index ?? _cameraIndex;
    _cameraIndex = nextIndex.clamp(0, _cameras.length - 1);
    final camera = _cameras[_cameraIndex];
    _cameraDescription = camera;
    final old = _camera;
    _camera = null;
    if (old != null) {
      if (old.value.isStreamingImages) await old.stopImageStream();
      await old.dispose();
    }
    final controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isAndroid ? ImageFormatGroup.yuv420 : ImageFormatGroup.bgra8888,
    );
    await controller.initialize();
    if (!mounted) {
      await controller.dispose();
      return;
    }
    setState(() {
      _camera = controller;
      _detections = [];
      _error = null;
    });
    if (_detecting) controller.startImageStream(_onCameraImage);
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2) return;
    final wasDetecting = _detecting;
    _stopDetection();
    await _initCamera((_cameraIndex + 1) % _cameras.length);
    if (wasDetecting && mounted) _startDetection();
  }

  void _toggleDetection() {
    if (_detecting) {
      _stopDetection();
    } else {
      _startDetection();
    }
  }

  void _startDetection() {
    final camera = _camera;
    if (camera == null || !camera.value.isInitialized) return;
    setState(() => _detecting = true);
    _fpsWindow = DateTime.now();
    _frameCount = 0;
    camera.startImageStream(_onCameraImage);
  }

  void _stopDetection() {
    final camera = _camera;
    if (camera != null && camera.value.isStreamingImages) {
      camera.stopImageStream();
    }
    if (mounted) {
      setState(() {
        _detecting = false;
        _processingFrame = false;
      });
    } else {
      _detecting = false;
      _processingFrame = false;
    }
  }

  Future<void> _onCameraImage(CameraImage image) async {
    if (!_detecting || _processingFrame || _processor == null) return;
    _processingFrame = true;
    try {
      final detections = await _processor!.processCameraImage(image);
      final controller = _camera;
      final sensorOrientation = _cameraDescription?.sensorOrientation ?? 0;
      final rotation = controller == null
          ? 0
          : (sensorOrientation + _quarterTurns(controller.value.deviceOrientation) * 90) % 360;
      final display = detections
          .map((d) => _rotateDetection(d, rotation, image.width, image.height))
          .toList();
      final swapped = rotation == 90 || rotation == 270;
      final displayWidth = swapped ? image.height : image.width;
      final displayHeight = swapped ? image.width : image.height;
      _frameCount++;
      final now = DateTime.now();
      final elapsed = now.difference(_fpsWindow).inMilliseconds;
      if (elapsed >= 1000) {
        _fps = _frameCount * 1000 / elapsed;
        _frameCount = 0;
        _fpsWindow = now;
      }
      if (mounted) {
        setState(() {
          _detections = display;
          _imageWidth = displayWidth;
          _imageHeight = displayHeight;
        });
      }
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    } finally {
      _processingFrame = false;
    }
  }

  bool _isLandscape(DeviceOrientation orientation) {
    return orientation == DeviceOrientation.landscapeLeft ||
        orientation == DeviceOrientation.landscapeRight;
  }

  int _quarterTurns(DeviceOrientation orientation) {
    switch (orientation) {
      case DeviceOrientation.portraitUp:
        return 0;
      case DeviceOrientation.landscapeRight:
        return 1;
      case DeviceOrientation.portraitDown:
        return 2;
      case DeviceOrientation.landscapeLeft:
        return 3;
    }
  }

  Detection _rotateDetection(Detection d, int rotation, int width, int height) {
    switch (rotation) {
      case 90:
        return Detection(
          x1: (height - d.y2).toDouble(),
          y1: d.x1,
          x2: (height - d.y1).toDouble(),
          y2: d.x2,
          score: d.score,
          classId: d.classId,
        );
      case 180:
        return Detection(
          x1: (width - d.x2).toDouble(),
          y1: (height - d.y2).toDouble(),
          x2: (width - d.x1).toDouble(),
          y2: (height - d.y1).toDouble(),
          score: d.score,
          classId: d.classId,
        );
      case 270:
        return Detection(
          x1: d.y1,
          y1: (width - d.x2).toDouble(),
          x2: d.y2,
          y2: (width - d.x1).toDouble(),
          score: d.score,
          classId: d.classId,
        );
      default:
        return d;
    }
  }

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Live ONNX Detection'),
        actions: [
          IconButton(
            tooltip: 'Switch camera',
            onPressed: _cameras.length > 1 ? _switchCamera : null,
            icon: const Icon(Icons.cameraswitch),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            child: Center(child: Text('${_fps.toStringAsFixed(1)} FPS')),
          ),
        ],
      ),
      body: _initializing
          ? const Center(child: CircularProgressIndicator())
          : _error != null && camera == null
              ? Center(child: Padding(padding: const EdgeInsets.all(16), child: Text(_error!)))
              : Column(
                  children: [
                    Expanded(
                      child: camera != null && camera.value.isInitialized
                          ? Center(
                              child: AspectRatio(
                                aspectRatio: _isLandscape(camera.value.deviceOrientation)
                                    ? camera.value.aspectRatio
                                    : 1 / camera.value.aspectRatio,
                                child: Stack(
                                  fit: StackFit.expand,
                                  children: [
                                    CameraPreview(camera),
                                    CustomPaint(
                                      painter: DetectionPainter(
                                        detections: _detections,
                                        imageWidth: _imageWidth,
                                        imageHeight: _imageHeight,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            )
                          : const Center(child: Text('Camera not ready')),
                    ),
                    _buildPanel(),
                  ],
                ),
    );
  }

  Widget _buildPanel() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      color: Colors.black87,
      child: SafeArea(
        top: false,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                const Text('Execution: ', style: TextStyle(fontSize: 12)),
                DropdownButton<_ExecutionMode>(
                  value: _mode,
                  onChanged: _switchingProvider
                      ? null
                      : (mode) {
                          if (mode != null) _changeMode(mode);
                        },
                  items: [
                    const DropdownMenuItem(
                      value: _ExecutionMode.auto,
                      child: Text('Auto'),
                    ),
                    DropdownMenuItem(
                      value: _ExecutionMode.gpu,
                      enabled: _availableProviders.contains(OrtProvider.NNAPI),
                      child: Text(_availableProviders.contains(OrtProvider.NNAPI)
                          ? 'GPU (NNAPI)'
                          : 'GPU (not available)'),
                    ),
                    const DropdownMenuItem(
                      value: _ExecutionMode.cpu,
                      child: Text('CPU (XNNPACK)'),
                    ),
                  ],
                ),
                if (_switchingProvider)
                  const Padding(
                    padding: EdgeInsets.only(left: 8),
                    child: SizedBox(
                      width: 14,
                      height: 14,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    ),
                  ),
              ],
            ),
            Text('Requested: $_provider', style: const TextStyle(fontSize: 12)),
            Text('Available: $_available', style: const TextStyle(fontSize: 12)),
            Text('Detections: ${_detections.length}', style: const TextStyle(fontSize: 12)),
            Text('Confidence: ${_confThreshold.toStringAsFixed(2)}',
                style: const TextStyle(fontSize: 12)),
            Slider(
              value: _confThreshold,
              min: 0.05,
              max: 0.8,
              divisions: 15,
              onChanged: (v) {
                setState(() => _confThreshold = v);
                _processor?.confidenceThreshold = v;
              },
            ),
            Text('NMS IoU: ${_iouThreshold.toStringAsFixed(2)}',
                style: const TextStyle(fontSize: 12)),
            Slider(
              value: _iouThreshold,
              min: 0.05,
              max: 0.95,
              divisions: 18,
              onChanged: (v) {
                setState(() => _iouThreshold = v);
                _processor?.iouThreshold = v;
              },
            ),
            if (_error != null)
              Text(_error!,
                  style: const TextStyle(color: Colors.redAccent, fontSize: 11),
                  maxLines: 2),
            Row(
              children: [
                FilledButton.icon(
                  onPressed: _camera != null ? _toggleDetection : null,
                  icon: Icon(_detecting ? Icons.stop : Icons.play_arrow),
                  label: Text(_detecting ? 'Stop' : 'Start'),
                ),
                const SizedBox(width: 12),
                Text(_detecting ? 'Running live inference' : 'Idle'),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class DetectionPainter extends CustomPainter {
  DetectionPainter({
    required this.detections,
    required this.imageWidth,
    required this.imageHeight,
  });

  final List<Detection> detections;
  final int imageWidth;
  final int imageHeight;

  @override
  void paint(Canvas canvas, Size size) {
    if (detections.isEmpty || imageWidth <= 0 || imageHeight <= 0) return;
    final scaleX = size.width / imageWidth;
    final scaleY = size.height / imageHeight;
    final boxPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;

    for (final d in detections) {
      final rect = Rect.fromLTRB(
        d.x1 * scaleX,
        d.y1 * scaleY,
        d.x2 * scaleX,
        d.y2 * scaleY,
      );
      final color = HSLColor.fromAHSL(
        1.0,
        (d.classId * 47 % 360).toDouble(),
        0.9,
        0.55,
      ).toColor();
      boxPaint.color = color;
      canvas.drawRect(rect, boxPaint);
      final label = '${d.label} ${(d.score * 100).toStringAsFixed(0)}%';
      final tp = TextPainter(
        text: TextSpan(text: label, style: const TextStyle(color: Colors.black, fontSize: 12)),
        textDirection: TextDirection.ltr,
      )..layout();
      final top = (rect.top - tp.height - 4).clamp(0.0, size.height - tp.height - 4);
      final labelRect = Rect.fromLTWH(rect.left, top, tp.width + 6, tp.height + 4);
      canvas.drawRect(labelRect, Paint()..color = color);
      tp.paint(canvas, Offset(rect.left + 3, top + 2));
    }
  }

  @override
  bool shouldRepaint(covariant DetectionPainter old) {
    return old.detections != detections ||
        old.imageWidth != imageWidth ||
        old.imageHeight != imageHeight;
  }
}
