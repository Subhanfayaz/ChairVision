import 'dart:typed_data';

import 'package:get/get.dart';

import '../models/analysis_models.dart';
import '../models/detection_models.dart';
import '../models/health_capabilities_models.dart';
import 'image_preparation_service.dart';
import 'settings_service.dart';

enum BackendConnectionState {
  checking,
  connected,
  modelUnavailable,
  disconnected,
}

/// Shared in-memory scan session state kept across related navigation routes
/// (no database, no persistent photo history).
class ScanSessionService extends GetxService {
  final connectionState = BackendConnectionState.checking.obs;
  final health = Rxn<HealthModel>();
  final capabilities = Rxn<CapabilitiesModel>();
  final lastConnectionMessage = ''.obs;

  final preparedImage = Rxn<PreparedImage>();
  final selectedImageBytes = Rxn<Uint8List>();
  final lastDetection = Rxn<DetectResponseModel>();
  final decodedAnnotatedBytes = Rxn<Uint8List>();
  final decodedEnhancedBytes = Rxn<Uint8List>();
  final lastComparison = Rxn<CompareResponseModel>();
  final lastPreprocessing = Rxn<PreprocessResponseModel>();
  final selectedChairId = Rxn<String>();

  // Session scan preferences initialized from SettingsService
  final profile = 'auto'.obs;
  final dipMode = 'adaptive'.obs;
  final confidence = 0.25.obs;
  final iou = 0.45.obs;
  final includeEnhanced = false.obs;
  final includeDiagnostics = false.obs;
  final outputFormat = 'jpeg'.obs;

  void syncFromSettings(SettingsService s) {
    profile.value = s.defaultProfile.value;
    dipMode.value = s.defaultDipMode.value;
    confidence.value = s.defaultConfidence.value;
    iou.value = s.defaultIou.value;
    includeEnhanced.value = s.includeEnhancedImage.value;
    includeDiagnostics.value = s.includeDiagnostics.value;
    outputFormat.value = s.outputFormat.value;
  }

  void setSelectedImage(PreparedImage image, Uint8List bytes) {
    preparedImage.value = image;
    selectedImageBytes.value = bytes;
    // Clear obsolete detection buffers when a new photo is chosen.
    lastDetection.value = null;
    decodedAnnotatedBytes.value = null;
    decodedEnhancedBytes.value = null;
    lastComparison.value = null;
    lastPreprocessing.value = null;
    selectedChairId.value = null;
  }

  void setDetectionResult(DetectResponseModel response) {
    lastDetection.value = response;
    decodedAnnotatedBytes.value = response.annotatedImage?.decodeBytes();
    decodedEnhancedBytes.value = response.enhancedImage?.decodeBytes();
    selectedChairId.value = null;
  }

  void clearSession() {
    preparedImage.value = null;
    selectedImageBytes.value = null;
    lastDetection.value = null;
    decodedAnnotatedBytes.value = null;
    decodedEnhancedBytes.value = null;
    lastComparison.value = null;
    lastPreprocessing.value = null;
    selectedChairId.value = null;
  }
}
