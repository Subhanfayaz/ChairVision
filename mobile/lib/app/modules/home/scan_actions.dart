import 'dart:io';

import 'package:flutter/material.dart';
import 'package:get/get.dart';
import 'package:image_picker/image_picker.dart';

import '../../core/network/api_exception.dart';
import '../../data/services/chairvision_api_service.dart';
import '../../data/services/image_preparation_service.dart';
import '../../data/services/preview_data_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';

class ScanActions {
  ScanActions._();

  static final ImagePicker _picker = ImagePicker();

  static Future<void> checkBackendConnectivity() async {
    final session = Get.find<ScanSessionService>();
    final api = Get.find<ChairVisionApiService>();
    session.connectionState.value = BackendConnectionState.checking;
    try {
      final health = await api.checkHealth();
      session.health.value = health;
      if (health.ready && health.model.loaded) {
        session.connectionState.value = BackendConnectionState.connected;
        session.lastConnectionMessage.value =
            'Connected (${health.model.device?.toUpperCase() ?? 'CPU'})';
        try {
          session.capabilities.value = await api.getCapabilities();
        } catch (_) {}
      } else {
        session.connectionState.value = BackendConnectionState.modelUnavailable;
        session.lastConnectionMessage.value =
            'Backend reached, model not ready.';
      }
    } on ApiException catch (e) {
      session.connectionState.value = BackendConnectionState.disconnected;
      session.lastConnectionMessage.value = e.message;
    } catch (_) {
      session.connectionState.value = BackendConnectionState.disconnected;
      session.lastConnectionMessage.value = 'Unable to reach backend.';
    }
  }

  static Future<void> pickFromGallery() async {
    try {
      final picked = await _picker.pickImage(source: ImageSource.gallery);
      if (picked == null) return;
      await handleCapturedFilePath(picked.path);
    } catch (e) {
      Get.snackbar(
        'Gallery Error',
        'Could not select photograph: $e',
        snackPosition: SnackPosition.BOTTOM,
      );
    }
  }

  static Future<void> handleCapturedFilePath(String path) async {
    final prepSvc = Get.find<ImagePreparationService>();
    final session = Get.find<ScanSessionService>();
    try {
      Get.dialog(
        const PopScope(
          canPop: false,
          child: Center(
            child: Card(
              child: Padding(
                padding: EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 16),
                    Text('Preparing photograph...'),
                  ],
                ),
              ),
            ),
          ),
        ),
        barrierDismissible: false,
      );
      final prepared = await prepSvc.prepare(path);
      final bytes = await File(prepared.filePath).readAsBytes();
      session.setSelectedImage(prepared, bytes);
      if (Get.isDialogOpen ?? false) Get.back();
      Get.toNamed(AppRoutes.imagePreview);
    } catch (e) {
      if (Get.isDialogOpen ?? false) Get.back();
      Get.snackbar(
        'Image Preparation Failed',
        e.toString(),
        snackPosition: SnackPosition.BOTTOM,
        duration: const Duration(seconds: 5),
      );
    }
  }

  /// Explicit Preview Mode loader — NEVER called on real API errors.
  static Future<void> loadPreviewSample() async {
    final previewSvc = Get.find<PreviewDataService>();
    final session = Get.find<ScanSessionService>();
    final bytes = await previewSvc.loadSampleImageBytes();
    final response = await previewSvc.loadSampleDetection();
    session.setSelectedImage(
      PreparedImage(
        filePath: 'preview_asset',
        originalPath: 'preview_asset',
        format: 'JPEG',
        width: response.imageInformation.originalWidth,
        height: response.imageInformation.originalHeight,
        fileSizeBytes: bytes.length,
        wasConverted: false,
        wasCompressed: false,
        isTempFile: false,
      ),
      bytes,
    );
    session.setDetectionResult(response);
    Get.toNamed(AppRoutes.results);
  }
}
