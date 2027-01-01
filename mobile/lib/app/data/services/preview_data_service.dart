import 'dart:convert';

import 'package:flutter/services.dart';

import '../models/detection_models.dart';

/// Loads explicitly labeled development preview fixtures from bundled assets.
/// Never invoked automatically when a real backend request fails.
class PreviewDataService {
  static const String sampleImageAsset = 'assets/preview/sample_classroom.jpg';
  static const String sampleJsonAsset =
      'assets/preview/sample_detect_response.json';

  Future<DetectResponseModel> loadSampleDetection() async {
    final raw = await rootBundle.loadString(sampleJsonAsset);
    final json = jsonDecode(raw) as Map<String, dynamic>;
    return DetectResponseModel.fromJson(json, isPreview: true);
  }

  Future<Uint8List> loadSampleImageBytes() async {
    final data = await rootBundle.load(sampleImageAsset);
    return data.buffer.asUint8List();
  }
}
