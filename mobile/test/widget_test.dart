import 'package:chairvision/app/app.dart';
import 'package:chairvision/app/data/models/detection_models.dart';
import 'package:chairvision/app/data/services/scan_session_service.dart';
import 'package:chairvision/app/data/services/settings_service.dart';
import 'package:chairvision/app/routes/app_routes.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:get/get.dart';
import 'package:shared_preferences/shared_preferences.dart';

DetectResponseModel _sampleResult({int count = 0}) =>
    DetectResponseModel.fromJson({
      'success': true,
      'request_id': 't1',
      'api_version': 'v1',
      'result': {
        'total_chairs': count,
        'detections': List.generate(
          count,
          (i) => {
            'id': 'chair_${(i + 1).toString().padLeft(2, '0')}',
            'chair_number': i + 1,
            'class_id': 56,
            'class_name': 'chair',
            'confidence': 0.85,
            'bbox': {
              'x1': 10,
              'y1': 20,
              'x2': 110,
              'y2': 120,
              'width': 100,
              'height': 100,
              'center_x': 60,
              'center_y': 70,
            },
            'normalized_bbox': {
              'x1': 0.01,
              'y1': 0.02,
              'x2': 0.11,
              'y2': 0.12,
              'width': 0.1,
              'height': 0.1,
              'center_x': 0.06,
              'center_y': 0.07,
            },
          },
        ),
        'confidence_statistics': {
          'minimum': count > 0 ? 0.85 : null,
          'maximum': count > 0 ? 0.85 : null,
          'mean': count > 0 ? 0.85 : null,
        },
      },
      'processing': {
        'requested_profile': 'auto',
        'selected_strategy': 'global',
        'inference_resolution': 640,
        'tiled_inference': false,
        'tiles_processed': 0,
        'selection_reason': 'test',
        'dip_mode': 'adaptive',
        'applied_algorithms': ['none'],
        'device': 'mps',
      },
      'image_information': {
        'original_width': 1000,
        'original_height': 1000,
        'processed_width': 1000,
        'processed_height': 1000,
        'exif_orientation': 1,
        'annotated_includes_banner': true,
        'coordinate_reference': 'original_normalized_image',
      },
      'quality': {
        'width': 1000,
        'height': 1000,
        'mean_luminance': 128,
        'brightness_class': 'normal',
        'exposure_class': 'balanced',
        'contrast_std': 40,
        'contrast_class': 'normal',
        'sharpness_laplacian_var': 120,
        'sharpness_class': 'moderate',
        'noise_sigma': 1.0,
        'noise_class': 'low',
        'recommendations': [],
      },
      'timings_ms': {
        'validation': 1,
        'preprocessing': 2,
        'inference': 3,
        'fusion': 0,
        'annotation': 1,
        'encoding': 2,
        'total': 9,
      },
      'images': {},
      'warnings': [],
    });

void main() {
  setUp(() {
    Get.reset();
    SharedPreferences.setMockInitialValues({});
  });

  testWidgets('Home screen renders hero and actions in light theme', (
    tester,
  ) async {
    final settings = await SettingsService().init();
    await tester.pumpWidget(
      ChairVisionApp(settingsService: settings, initialRoute: AppRoutes.main),
    );
    await tester.pumpAndSettle();

    expect(find.text('Scan your classroom.'), findsOneWidget);
    expect(find.text('Capture Classroom Photo'), findsOneWidget);
    expect(find.text('Select from Gallery'), findsOneWidget);
  });

  testWidgets('Detection config screen shows all four profiles', (
    tester,
  ) async {
    final settings = await SettingsService().init();
    await tester.pumpWidget(
      ChairVisionApp(
        settingsService: settings,
        initialRoute: AppRoutes.detectionConfig,
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Auto'), findsOneWidget);
    expect(find.text('Fast'), findsOneWidget);
    // 'Balanced' appears both as a detection profile card and a DIP mode chip.
    expect(find.text('Balanced'), findsNWidgets(2));
    expect(find.text('High Accuracy'), findsOneWidget);
  });

  testWidgets('Results screen handles zero-chair and dark theme cleanly', (
    tester,
  ) async {
    final settings = await SettingsService().init();
    await settings.setThemeMode(ThemeMode.dark);
    await tester.pumpWidget(
      ChairVisionApp(
        settingsService: settings,
        initialRoute: AppRoutes.results,
      ),
    );
    Get.find<ScanSessionService>().setDetectionResult(_sampleResult(count: 0));
    await tester.pumpAndSettle();

    expect(
      find.text('No chairs were detected in this photograph.'),
      findsOneWidget,
    );
    expect(find.text('0'), findsOneWidget);
  });

  testWidgets('Results screen displays chair count and confidence', (
    tester,
  ) async {
    final settings = await SettingsService().init();
    await tester.pumpWidget(
      ChairVisionApp(
        settingsService: settings,
        initialRoute: AppRoutes.results,
      ),
    );
    Get.find<ScanSessionService>().setDetectionResult(_sampleResult(count: 3));
    await tester.pumpAndSettle();

    expect(find.text('3'), findsOneWidget);
    expect(find.textContaining('85.0%'), findsOneWidget);
  });
}
