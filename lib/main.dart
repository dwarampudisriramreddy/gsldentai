import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';

import 'detection_page.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const LiveDetectionApp());
}

class LiveDetectionApp extends StatelessWidget {
  const LiveDetectionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Live ONNX Detection',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: Colors.green,
        useMaterial3: true,
        brightness: Brightness.dark,
      ),
      home: const PermissionGate(),
    );
  }
}

class PermissionGate extends StatefulWidget {
  const PermissionGate({super.key});

  @override
  State<PermissionGate> createState() => _PermissionGateState();
}

class _PermissionGateState extends State<PermissionGate> {
  bool _checking = true;
  bool _granted = false;

  @override
  void initState() {
    super.initState();
    _request();
  }

  Future<void> _request() async {
    final status = await Permission.camera.request();
    if (!mounted) return;
    setState(() {
      _granted = status.isGranted;
      _checking = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    if (_checking) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }
    if (!_granted) {
      return Scaffold(
        body: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text('Camera permission is required for live detection.'),
                const SizedBox(height: 16),
                FilledButton(onPressed: _request, child: const Text('Grant permission')),
                const SizedBox(height: 8),
                TextButton(onPressed: openAppSettings, child: const Text('Open settings')),
              ],
            ),
          ),
        ),
      );
    }
    return const DetectionPage();
  }
}
