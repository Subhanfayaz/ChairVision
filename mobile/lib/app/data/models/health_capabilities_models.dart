class ModelHealthModel {
  const ModelHealthModel({
    required this.name,
    required this.loaded,
    this.chairClassId,
    this.device,
  });

  factory ModelHealthModel.fromJson(Map<String, dynamic> json) =>
      ModelHealthModel(
        name: (json['name'] as String?) ?? 'YOLO11n',
        loaded: (json['loaded'] as bool?) ?? false,
        chairClassId: (json['chair_class_id'] as num?)?.toInt(),
        device: json['device'] as String?,
      );

  final String name;
  final bool loaded;
  final int? chairClassId;
  final String? device;
}

class HealthModel {
  const HealthModel({
    required this.status,
    required this.ready,
    required this.model,
    required this.apiVersion,
  });

  factory HealthModel.fromJson(Map<String, dynamic> json) => HealthModel(
    status: (json['status'] as String?) ?? 'unknown',
    ready: (json['ready'] as bool?) ?? false,
    model: ModelHealthModel.fromJson(
      (json['model'] as Map<String, dynamic>?) ?? const {},
    ),
    apiVersion: (json['api_version'] as String?) ?? 'v1',
  );

  final String status;
  final bool ready;
  final ModelHealthModel model;
  final String apiVersion;
}

class NumericRangeModel {
  const NumericRangeModel({
    required this.min,
    required this.max,
    required this.defaultValue,
  });

  factory NumericRangeModel.fromJson(Map<String, dynamic> json) =>
      NumericRangeModel(
        min: (json['min'] as num).toDouble(),
        max: (json['max'] as num).toDouble(),
        defaultValue: (json['default'] as num).toDouble(),
      );

  final double min;
  final double max;
  final double defaultValue;
}

class CapabilitiesModel {
  const CapabilitiesModel({
    required this.appName,
    required this.apiVersion,
    required this.modelName,
    required this.chairClassId,
    required this.supportedProfiles,
    required this.profileDescriptions,
    required this.defaultProfile,
    required this.supportedDipModes,
    required this.defaultDipMode,
    required this.supportedImageFormats,
    required this.maxUploadBytes,
    required this.maxUploadMb,
    required this.maxImagePixels,
    required this.confidenceRange,
    required this.iouRange,
    required this.supportedInferenceResolutions,
    required this.defaultInferenceResolution,
    required this.supportedOutputFormats,
    required this.defaultOutputFormat,
    required this.defaultOutputQuality,
    required this.comparisonAvailable,
    required this.tiledInferenceAvailable,
    required this.actualDevice,
    required this.limitations,
  });

  factory CapabilitiesModel.fromJson(Map<String, dynamic> json) {
    final descRaw =
        (json['profile_descriptions'] as Map<String, dynamic>?) ?? {};
    return CapabilitiesModel(
      appName: (json['app_name'] as String?) ?? 'ChairVision API',
      apiVersion: (json['api_version'] as String?) ?? 'v1',
      modelName: (json['model_name'] as String?) ?? 'YOLO11n',
      chairClassId: (json['chair_class_id'] as num?)?.toInt() ?? 56,
      supportedProfiles: ((json['supported_profiles'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      profileDescriptions: descRaw.map((k, v) => MapEntry(k, v.toString())),
      defaultProfile: (json['default_profile'] as String?) ?? 'auto',
      supportedDipModes: ((json['supported_dip_modes'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      defaultDipMode: (json['default_dip_mode'] as String?) ?? 'adaptive',
      supportedImageFormats: ((json['supported_image_formats'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      maxUploadBytes: (json['max_upload_bytes'] as num?)?.toInt() ?? 15728640,
      maxUploadMb: (json['max_upload_mb'] as num?)?.toDouble() ?? 15.0,
      maxImagePixels: (json['max_image_pixels'] as num?)?.toInt() ?? 25000000,
      confidenceRange: NumericRangeModel.fromJson(
        json['confidence_range'] as Map<String, dynamic>,
      ),
      iouRange: NumericRangeModel.fromJson(
        json['iou_range'] as Map<String, dynamic>,
      ),
      supportedInferenceResolutions:
          ((json['supported_inference_resolutions'] as List?) ?? [])
              .map((e) => (e as num).toInt())
              .toList(),
      defaultInferenceResolution:
          (json['default_inference_resolution'] as num?)?.toInt() ?? 640,
      supportedOutputFormats:
          ((json['supported_output_formats'] as List?) ?? [])
              .map((e) => e.toString())
              .toList(),
      defaultOutputFormat: (json['default_output_format'] as String?) ?? 'jpeg',
      defaultOutputQuality:
          (json['default_output_quality'] as num?)?.toInt() ?? 85,
      comparisonAvailable: (json['comparison_available'] as bool?) ?? false,
      tiledInferenceAvailable:
          (json['tiled_inference_available'] as bool?) ?? false,
      actualDevice: (json['actual_device'] as String?) ?? 'cpu',
      limitations: ((json['limitations'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
    );
  }

  final String appName;
  final String apiVersion;
  final String modelName;
  final int chairClassId;
  final List<String> supportedProfiles;
  final Map<String, String> profileDescriptions;
  final String defaultProfile;
  final List<String> supportedDipModes;
  final String defaultDipMode;
  final List<String> supportedImageFormats;
  final int maxUploadBytes;
  final double maxUploadMb;
  final int maxImagePixels;
  final NumericRangeModel confidenceRange;
  final NumericRangeModel iouRange;
  final List<int> supportedInferenceResolutions;
  final int defaultInferenceResolution;
  final List<String> supportedOutputFormats;
  final String defaultOutputFormat;
  final int defaultOutputQuality;
  final bool comparisonAvailable;
  final bool tiledInferenceAvailable;
  final String actualDevice;
  final List<String> limitations;
}
