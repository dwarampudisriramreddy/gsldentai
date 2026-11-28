import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'yolo_processor.dart';

class DetectionPage extends StatefulWidget {
  const DetectionPage({super.key});

  @override
  State<DetectionPage> createState() => _DetectionPageState();
}

class _DetectionPageState extends State<DetectionPage> with WidgetsBindingObserver {
  CameraController? _camera;
  OrtSession? _session;
  YoloProcessor? _processor;
  bool _initializing = true;
  bool _detecting = false;
  bool _processingFrame = false;
  String? _error;
  String _provider = '...';
  List<Detection> _detections = [];
  double _fps = 0;
  int _frameCount = 0;
  DateTime _fpsWindow = DateTime.now();
  int _imageWidth = 1;
  int _imageHeight = 1;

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
      await _initModel();
      await _initCamera();
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    } finally {
      if (mounted) setState(() => _initializing = false);
    }
  }

  Future<void> _initModel() async {
    final ort = OnnxRuntime();
    final available = await ort.getAvailableProviders();
    // Prefer GPU-accelerated providers on Android, fall back to CPU.
    final preferred = <OrtProvider>[
      OrtProvider.NNAPI,
      OrtProvider.XNNPACK,
      OrtProvider.CPU,
    ];
    final selected = preferred.where((p) => available.contains(p)).toList();
    final options = OrtSessionOptions(
      providers: selected.isNotEmpty ? selected : null,
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    );
    _session = await ort.createSessionFromAsset(
      'assets/models/multiview96_640.onnx',
      options: options,
    );
    _processor = YoloProcessor(session: _session!);
    await _processor!.init();
    _provider = selected.isNotEmpty ? selected.map((p) => p.name).join(' > ') : 'default';
    if (mounted) setState(() {});
  }

  Future<void> _initCamera() async {
    final cameras = await availableCameras();
    if (cameras.isEmpty) throw Exception('No camera found');
    final camera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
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
    setState(() => _camera = controller);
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
          _detections = detections;
          _imageWidth = image.width;
          _imageHeight = image.height;
        });
      }
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    } finally {
      _processingFrame = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Live ONNX Detection'),
        actions: [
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
                          ? Stack(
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
            Text('Provider: $_provider', style: const TextStyle(fontSize: 12)),
            Text('Detections: ${_detections.length}', style: const TextStyle(fontSize: 12)),
            if (_error != null)
              Text(_error!, style: const TextStyle(color: Colors.redAccent, fontSize: 11), maxLines: 2),
            const SizedBox(height: 8),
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
      ..strokeWidth = 2.0
      ..color = Colors.greenAccent;
    final bgPaint = Paint()..color = Colors.black54;

    for (final d in detections) {
      final rect = Rect.fromLTRB(
        d.x1 * scaleX,
        d.y1 * scaleY,
        d.x2 * scaleX,
        d.y2 * scaleY,
      );
      boxPaint.color = Colors.primaries[d.classId % Colors.primaries.length];
      canvas.drawRect(rect, boxPaint);
      final label = '${d.label} ${(d.score * 100).toStringAsFixed(0)}%';
      final tp = TextPainter(
        text: TextSpan(text: label, style: const TextStyle(color: Colors.white, fontSize: 12)),
        textDirection: TextDirection.ltr,
      )..layout();
      final labelRect = Rect.fromLTWH(rect.left, rect.top - tp.height - 4, tp.width + 6, tp.height + 4);
      canvas.drawRect(labelRect, bgPaint);
      tp.paint(canvas, Offset(rect.left + 3, rect.top - tp.height - 2));
    }
  }

  @override
  bool shouldRepaint(covariant DetectionPainter old) {
    return old.detections != detections ||
        old.imageWidth != imageWidth ||
        old.imageHeight != imageHeight;
  }
}
