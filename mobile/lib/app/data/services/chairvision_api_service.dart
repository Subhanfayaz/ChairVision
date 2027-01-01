import 'package:dio/dio.dart';

import '../../core/config/api_config.dart';
import '../../core/network/api_client.dart';
import '../models/analysis_models.dart';
import '../models/detection_models.dart';
import '../models/health_capabilities_models.dart';

class ChairVisionApiService {
  ChairVisionApiService(this._client);

  final ApiClient _client;

  String get baseUrl => _client.baseUrl;

  void updateBaseUrl(String newBaseUrl) => _client.updateBaseUrl(newBaseUrl);

  Future<HealthModel> checkHealth({CancelToken? cancelToken}) async {
    final json = await _client.getJson(
      ApiEndpoints.health,
      timeout: ApiConfig.healthTimeout,
      cancelToken: cancelToken,
    );
    return HealthModel.fromJson(json);
  }

  Future<bool> checkReady({CancelToken? cancelToken}) async {
    try {
      final json = await _client.getJson(
        ApiEndpoints.healthReady,
        timeout: ApiConfig.healthTimeout,
        cancelToken: cancelToken,
      );
      return (json['ready'] as bool?) ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<CapabilitiesModel> getCapabilities({CancelToken? cancelToken}) async {
    final json = await _client.getJson(
      ApiEndpoints.capabilities,
      timeout: ApiConfig.healthTimeout,
      cancelToken: cancelToken,
    );
    return CapabilitiesModel.fromJson(json);
  }

  Future<DetectResponseModel> detectChairs({
    required String filePath,
    required String profile,
    required String mode,
    required double confidence,
    required double iou,
    bool includeAnnotatedImage = true,
    bool includeEnhancedImage = false,
    bool includeOriginalImage = false,
    bool includeDiagnostics = false,
    String outputFormat = 'jpeg',
    int outputQuality = 85,
    ProgressCallback? onSendProgress,
    CancelToken? cancelToken,
  }) async {
    final formData = FormData.fromMap({
      'image': await MultipartFile.fromFile(filePath, filename: 'upload.jpg'),
      'profile': profile,
      'mode': mode,
      'confidence': confidence.toStringAsFixed(2),
      'iou': iou.toStringAsFixed(2),
      'include_annotated_image': includeAnnotatedImage.toString(),
      'include_enhanced_image': includeEnhancedImage.toString(),
      'include_original_image': includeOriginalImage.toString(),
      'include_diagnostics': includeDiagnostics.toString(),
      'output_format': outputFormat,
      'output_quality': outputQuality.toString(),
    });
    final json = await _client.postMultipart(
      ApiEndpoints.detect,
      formData: formData,
      onSendProgress: onSendProgress,
      cancelToken: cancelToken,
    );
    return DetectResponseModel.fromJson(json);
  }

  Future<CompareResponseModel> compareDetections({
    required String filePath,
    required String profile,
    required String mode,
    required double confidence,
    required double iou,
    bool sameSize = true,
    bool includeImages = true,
    String outputFormat = 'jpeg',
    int outputQuality = 85,
    ProgressCallback? onSendProgress,
    CancelToken? cancelToken,
  }) async {
    final formData = FormData.fromMap({
      'image': await MultipartFile.fromFile(filePath, filename: 'compare.jpg'),
      'profile': profile,
      'mode': mode,
      'confidence': confidence.toStringAsFixed(2),
      'iou': iou.toStringAsFixed(2),
      'same_size': sameSize.toString(),
      'include_images': includeImages.toString(),
      'output_format': outputFormat,
      'output_quality': outputQuality.toString(),
    });
    final json = await _client.postMultipart(
      ApiEndpoints.compare,
      formData: formData,
      onSendProgress: onSendProgress,
      cancelToken: cancelToken,
    );
    return CompareResponseModel.fromJson(json);
  }

  Future<PreprocessResponseModel> preprocessImage({
    required String filePath,
    required String mode,
    bool includeEnhancedImage = true,
    bool includeEdgeImages = true,
    bool includeHistograms = true,
    String outputFormat = 'jpeg',
    int outputQuality = 85,
    ProgressCallback? onSendProgress,
    CancelToken? cancelToken,
  }) async {
    final formData = FormData.fromMap({
      'image': await MultipartFile.fromFile(filePath, filename: 'dip.jpg'),
      'mode': mode,
      'include_enhanced_image': includeEnhancedImage.toString(),
      'include_edge_images': includeEdgeImages.toString(),
      'include_histograms': includeHistograms.toString(),
      'output_format': outputFormat,
      'output_quality': outputQuality.toString(),
    });
    final json = await _client.postMultipart(
      ApiEndpoints.preprocess,
      formData: formData,
      onSendProgress: onSendProgress,
      cancelToken: cancelToken,
    );
    return PreprocessResponseModel.fromJson(json);
  }
}
