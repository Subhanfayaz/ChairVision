import 'dart:convert';
import 'dart:typed_data';

import 'package:chairvision/app/core/utils/formatters.dart';
import 'package:chairvision/app/core/utils/image_utils.dart';
import 'package:chairvision/app/core/utils/safe_base64_decoder.dart';
import 'package:chairvision/app/core/utils/validators.dart';
import 'package:chairvision/app/data/models/analysis_models.dart';
import 'package:chairvision/app/data/models/detection_models.dart';
import 'package:chairvision/app/data/models/health_capabilities_models.dart';
import 'package:chairvision/app/data/services/image_preparation_service.dart';
import 'package:chairvision/app/data/services/settings_service.dart';
import 'package:flutter/painting.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  group('Model parsing', () {
    test('parses HealthModel and CapabilitiesModel', () {
      final h = HealthModel.fromJson({
        'status': 'healthy',
        'ready': true,
        'api_version': 'v1',
        'model': {
          'name': 'YOLO11n',
          'loaded': true,
          'chair_class_id': 56,
          'device': 'mps',
        },
      });
      expect(h.ready, isTrue);
      expect(h.model.chairClassId, 56);
      expect(h.model.device, 'mps');

      final c = CapabilitiesModel.fromJson({
        'app_name': 'ChairVision API',
        'api_version': 'v1',
        'model_name': 'YOLO11n',
        'chair_class_id': 56,
        'supported_profiles': ['fast', 'balanced', 'high_accuracy', 'auto'],
        'profile_descriptions': {'auto': 'Auto'},
        'default_profile': 'auto',
        'supported_dip_modes': [
          'original',
          'balanced',
          'low_light',
          'adaptive',
        ],
        'default_dip_mode': 'adaptive',
        'supported_image_formats': ['JPEG', 'PNG', 'WEBP'],
        'max_upload_bytes': 15728640,
        'max_upload_mb': 15.0,
        'max_image_pixels': 25000000,
        'confidence_range': {'min': 0.1, 'max': 0.9, 'default': 0.25},
        'iou_range': {'min': 0.1, 'max': 0.9, 'default': 0.45},
        'supported_inference_resolutions': [640, 960, 1280],
        'default_inference_resolution': 640,
        'supported_output_formats': ['jpeg', 'png'],
        'default_output_format': 'jpeg',
        'default_output_quality': 85,
        'comparison_available': true,
        'tiled_inference_available': true,
        'actual_device': 'mps',
        'limitations': ['Limit 1'],
      });
      expect(c.supportedProfiles.length, 4);
      expect(c.confidenceRange.defaultValue, 0.25);
    });

    test(
      'parses zero-chair DetectResponseModel with null confidence stats',
      () {
        final d = DetectResponseModel.fromJson({
          'success': true,
          'request_id': 'req1',
          'api_version': 'v1',
          'result': {
            'total_chairs': 0,
            'detections': [],
            'confidence_statistics': {
              'minimum': null,
              'maximum': null,
              'mean': null,
            },
          },
          'processing': {
            'requested_profile': 'auto',
            'selected_strategy': 'global',
            'inference_resolution': 640,
            'tiled_inference': false,
            'tiles_processed': 0,
            'selection_reason': 'zero',
            'dip_mode': 'adaptive',
            'applied_algorithms': ['none'],
            'device': 'mps',
          },
          'image_information': {
            'original_width': 640,
            'original_height': 480,
            'processed_width': 640,
            'processed_height': 480,
            'exif_orientation': 1,
            'annotated_includes_banner': true,
            'coordinate_reference': 'original_normalized_image',
          },
          'quality': {
            'width': 640,
            'height': 480,
            'mean_luminance': 120.0,
            'brightness_class': 'normal',
            'exposure_class': 'balanced',
            'contrast_std': 40.0,
            'contrast_class': 'normal',
            'sharpness_laplacian_var': 150.0,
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
        expect(d.result.totalChairs, 0);
        expect(d.result.confidenceStatistics.mean, isNull);
      },
    );

    test('rejects mismatched total_chairs vs detections length', () {
      expect(
        () => DetectionResultBlockModel.fromJson({
          'total_chairs': 5,
          'detections': [],
          'confidence_statistics': {},
        }),
        throwsFormatException,
      );
    });

    test('parses CompareResponseModel and PreprocessResponseModel', () {
      final q = {
        'width': 100,
        'height': 100,
        'mean_luminance': 50.0,
        'brightness_class': 'dark',
        'exposure_class': 'underexposed',
        'contrast_std': 20.0,
        'contrast_class': 'low',
        'sharpness_laplacian_var': 40.0,
        'sharpness_class': 'blurry',
        'noise_sigma': 1.0,
        'noise_class': 'low',
        'recommendations': [],
      };
      final cmp = CompareResponseModel.fromJson({
        'request_id': 'r2',
        'locked_strategy': 'global',
        'controlled_same_size': true,
        'inference_resolution': 960,
        'tiled_inference': false,
        'tiles_processed': 0,
        'dip_mode': 'adaptive',
        'applied_algorithms': ['adaptive_gamma'],
        'original_count': 4,
        'enhanced_count': 5,
        'count_difference': 1,
        'original_confidence_statistics': {'mean': 0.5},
        'enhanced_confidence_statistics': {'mean': 0.6},
        'mean_confidence_difference': 0.1,
        'original_quality': q,
        'enhanced_quality': q,
        'timings_ms': {'total': 123.4},
        'images': {},
        'warnings': [],
      });
      expect(cmp.countDifference, 1);
      expect(cmp.lockedStrategy, 'global');

      final prep = PreprocessResponseModel.fromJson({
        'request_id': 'r3',
        'dip_mode': 'low_light',
        'applied_algorithms': ['clahe_lab'],
        'original_quality': q,
        'enhanced_quality': q,
        'total_processing_time_ms': 22.5,
        'images': {},
        'warnings': [],
      });
      expect(prep.dipMode, 'low_light');
    });
  });

  group('Validators, formatters, base64, format detection, coordinates', () {
    test('validates backend URLs safely', () {
      expect(
        AppValidators.validateBackendUrl('http://192.168.100.224:8000'),
        isNull,
      );
      expect(
        AppValidators.validateBackendUrl('https://cv.up.railway.app'),
        isNull,
      );
      expect(AppValidators.validateBackendUrl(''), isNotNull);
      expect(AppValidators.validateBackendUrl('ftp://host'), isNotNull);
      expect(
        AppValidators.normalizeBaseUrl('https://a.com///'),
        'https://a.com',
      );
    });

    test('decodes base64 safely', () {
      final raw = base64Encode([1, 2, 3, 4]);
      expect(
        SafeBase64Decoder.tryDecode(raw),
        Uint8List.fromList([1, 2, 3, 4]),
      );
      expect(
        SafeBase64Decoder.tryDecode('data:image/jpeg;base64,$raw'),
        Uint8List.fromList([1, 2, 3, 4]),
      );
      expect(SafeBase64Decoder.tryDecode('%%%invalid%%%'), isNull);
    });

    test('detects image magic bytes accurately', () {
      expect(
        ImagePreparationService.detectFormat(
          Uint8List.fromList([0xFF, 0xD8, 0xFF, 0xE0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ),
        'JPEG',
      );
      expect(
        ImagePreparationService.detectFormat(
          Uint8List.fromList([
            0x89,
            0x50,
            0x4E,
            0x47,
            0x0D,
            0x0A,
            0x1A,
            0x0A,
            0,
            0,
            0,
            0,
          ]),
        ),
        'PNG',
      );
      expect(
        ImagePreparationService.detectFormat(
          Uint8List.fromList([
            0x52,
            0x49,
            0x46,
            0x46,
            0,
            0,
            0,
            0,
            0x57,
            0x45,
            0x42,
            0x50,
          ]),
        ),
        'WEBP',
      );
      expect(
        ImagePreparationService.detectFormat(
          Uint8List.fromList([0, 0, 0, 24, ...'ftypheic'.codeUnits]),
        ),
        'HEIC',
      );
    });

    test('maps bounding boxes accounting for BoxFit.contain letterboxing', () {
      // 1000x500 landscape inside 400x400 square -> scale 0.4, offsetY = 100
      final rect = CoordinateMapper.mapBoxToDisplay(
        x1: 0,
        y1: 0,
        x2: 1000,
        y2: 500,
        imageWidth: 1000,
        imageHeight: 500,
        displaySize: const Size(400, 400),
      );
      expect(rect.left, 0);
      expect(rect.right, 400);
      expect(rect.top, 100);
      expect(rect.bottom, 300);
    });

    test('formatters handle null cleanly', () {
      expect(AppFormatters.percent(null), '—');
      expect(AppFormatters.percent(0.875), '87.5%');
      expect(AppFormatters.millis(1500), '1.50 s');
    });

    test('SettingsService persists lightweight preferences', () async {
      SharedPreferences.setMockInitialValues({});
      final svc = await SettingsService().init();
      await svc.setBackendUrl('https://chairvision.up.railway.app/');
      expect(svc.backendUrl.value, 'https://chairvision.up.railway.app');

      final reloaded = await SettingsService().init();
      expect(reloaded.backendUrl.value, 'https://chairvision.up.railway.app');
    });
  });
}
