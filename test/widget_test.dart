import 'package:flutter_test/flutter_test.dart';

import 'package:live_detection_app/main.dart';

void main() {
  testWidgets('App builds smoke test', (WidgetTester tester) async {
    await tester.pumpWidget(const LiveDetectionApp());
    expect(find.byType(LiveDetectionApp), findsOneWidget);
  });
}
