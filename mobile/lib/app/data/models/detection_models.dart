import 'dart:typed_data';

import '../../core/utils/safe_base64_decoder.dart';

class EncodedImageModel {
  const EncodedImageModel({
    required this.mimeType,
    required this.encoding,
    required this.width,
    required this.height,
    required this.byteSize,
    required this.data,
  });

  factory EncodedImageModel.fromJson(Map<String, dynamic> json) =>
      EncodedImageModel(
        mimeType: (json['mime_type'] as String?) ?? 'image/jpeg',
        encoding: (json['encoding'] as String?) ?? 'base64',
        width: (json['width'] as num).toInt(),
        height: (json['height'] as num).toInt(),
        byteSize: (json['byte_size'] as num).toInt(),
        data: (json['data'] as String?) ?? '',
      );

  final String mimeType;
  final String encoding;
  final int width;
  final int height;
  final int byteSize;
  final String data;

  Uint8List? decodeBytes() => SafeBase64Decoder.tryDecode(data);
}

class BBoxModel {
  const BBoxModel({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.width,
    required this.height,
    required this.centerX,
    required this.centerY,
  });

  factory BBoxModel.fromJson(Map<String, dynamic> json) => BBoxModel(
    x1: (json['x1'] as num).toDouble(),
    y1: (json['y1'] as num).toDouble(),
    x2: (json['x2'] as num).toDouble(),
    y2: (json['y2'] as num).toDouble(),
    width: (json['width'] as num).toDouble(),
    height: (json['height'] as num).toDouble(),
    centerX: (json['center_x'] as num).toDouble(),
    centerY: (json['center_y'] as num).toDouble(),
  );

  final double x1;
  final double y1;
  final double x2;
  final double y2;
  final double width;
  final double height;
  final double centerX;
  final double centerY;
}

class DetectionItemModel {
  const DetectionItemModel({
    required this.id,
    required this.chairNumber,
    required this.classId,
    required this.className,
    required this.confidence,
    required this.bbox,
    required this.normalizedBBox,
  });

  factory DetectionItemModel.fromJson(Map<String, dynamic> json) =>
      DetectionItemModel(
        id: json['id'] as String,
        chairNumber: (json['chair_number'] as num).toInt(),
        classId: (json['class_id'] as num).toInt(),
        className: (json['class_name'] as String?) ?? 'chair',
        confidence: (json['confidence'] as num).toDouble(),
        bbox: BBoxModel.fromJson(json['bbox'] as Map<String, dynamic>),
        normalizedBBox: BBoxModel.fromJson(
          json['normalized_bbox'] as Map<String, dynamic>,
        ),
      );

  final String id;
  final int chairNumber;
  final int classId;
  final String className;
  final double confidence;
  final BBoxModel bbox;
  final BBoxModel normalizedBBox;
}

class ConfidenceStatsModel {
  const ConfidenceStatsModel({this.minimum, this.maximum, this.mean});

  factory ConfidenceStatsModel.fromJson(Map<String, dynamic> json) =>
      ConfidenceStatsModel(
        minimum: (json['minimum'] as num?)?.toDouble(),
        maximum: (json['maximum'] as num?)?.toDouble(),
        mean: (json['mean'] as num?)?.toDouble(),
      );

  final double? minimum;
  final double? maximum;
  final double? mean;
}

class DetectionResultBlockModel {
  const DetectionResultBlockModel({
    required this.totalChairs,
    required this.detections,
    required this.confidenceStatistics,
  });

  factory DetectionResultBlockModel.fromJson(Map<String, dynamic> json) {
    final rawList = (json['detections'] as List?) ?? [];
    final items = rawList
        .map((e) => DetectionItemModel.fromJson(e as Map<String, dynamic>))
        .toList();
    final total = (json['total_chairs'] as num).toInt();
    if (total != items.length) {
      throw FormatException(
        'Malformed response: total_chairs ($total) != detections length (${items.length}).',
      );
    }
    return DetectionResultBlockModel(
      totalChairs: total,
      detections: items,
      confidenceStatistics: ConfidenceStatsModel.fromJson(
        (json['confidence_statistics'] as Map<String, dynamic>?) ?? const {},
      ),
    );
  }

  final int totalChairs;
  final List<DetectionItemModel> detections;
  final ConfidenceStatsModel confidenceStatistics;
}

class QualityMetricsModel {
  const QualityMetricsModel({
    required this.width,
    required this.height,
    required this.meanLuminance,
    required this.brightnessClass,
    required this.exposureClass,
    required this.contrastStd,
    required this.contrastClass,
    required this.sharpnessLaplacianVar,
    required this.sharpnessClass,
    required this.noiseSigma,
    required this.noiseClass,
    required this.recommendations,
  });

  factory QualityMetricsModel.fromJson(Map<String, dynamic> json) =>
      QualityMetricsModel(
        width: (json['width'] as num).toInt(),
        height: (json['height'] as num).toInt(),
        meanLuminance: (json['mean_luminance'] as num).toDouble(),
        brightnessClass: (json['brightness_class'] as String?) ?? 'unknown',
        exposureClass: (json['exposure_class'] as String?) ?? 'unknown',
        contrastStd: (json['contrast_std'] as num).toDouble(),
        contrastClass: (json['contrast_class'] as String?) ?? 'unknown',
        sharpnessLaplacianVar: (json['sharpness_laplacian_var'] as num)
            .toDouble(),
        sharpnessClass: (json['sharpness_class'] as String?) ?? 'unknown',
        noiseSigma: (json['noise_sigma'] as num).toDouble(),
        noiseClass: (json['noise_class'] as String?) ?? 'unknown',
        recommendations: ((json['recommendations'] as List?) ?? [])
            .map((e) => e.toString())
            .toList(),
      );

  final int width;
  final int height;
  final double meanLuminance;
  final String brightnessClass;
  final String exposureClass;
  final double contrastStd;
  final String contrastClass;
  final double sharpnessLaplacianVar;
  final String sharpnessClass;
  final double noiseSigma;
  final String noiseClass;
  final List<String> recommendations;
}

class ImageInformationModel {
  const ImageInformationModel({
    required this.originalWidth,
    required this.originalHeight,
    required this.processedWidth,
    required this.processedHeight,
    required this.exifOrientation,
    required this.annotatedIncludesBanner,
    required this.coordinateReference,
  });

  factory ImageInformationModel.fromJson(Map<String, dynamic> json) =>
      ImageInformationModel(
        originalWidth: (json['original_width'] as num).toInt(),
        originalHeight: (json['original_height'] as num).toInt(),
        processedWidth: (json['processed_width'] as num).toInt(),
        processedHeight: (json['processed_height'] as num).toInt(),
        exifOrientation: (json['exif_orientation'] as num?)?.toInt() ?? 1,
        annotatedIncludesBanner:
            (json['annotated_includes_banner'] as bool?) ?? true,
        coordinateReference:
            (json['coordinate_reference'] as String?) ??
            'original_normalized_image',
      );

  final int originalWidth;
  final int originalHeight;
  final int processedWidth;
  final int processedHeight;
  final int exifOrientation;
  final bool annotatedIncludesBanner;
  final String coordinateReference;
}

class ProcessingInfoModel {
  const ProcessingInfoModel({
    required this.requestedProfile,
    required this.selectedStrategy,
    required this.inferenceResolution,
    required this.tiledInference,
    required this.tilesProcessed,
    required this.selectionReason,
    required this.dipMode,
    required this.appliedAlgorithms,
    required this.device,
    this.preFusionCount,
    this.suppressedDuplicatesCount,
  });

  factory ProcessingInfoModel.fromJson(Map<String, dynamic> json) =>
      ProcessingInfoModel(
        requestedProfile: (json['requested_profile'] as String?) ?? 'auto',
        selectedStrategy: (json['selected_strategy'] as String?) ?? 'global',
        inferenceResolution:
            (json['inference_resolution'] as num?)?.toInt() ?? 640,
        tiledInference: (json['tiled_inference'] as bool?) ?? false,
        tilesProcessed: (json['tiles_processed'] as num?)?.toInt() ?? 0,
        selectionReason: (json['selection_reason'] as String?) ?? '',
        dipMode: (json['dip_mode'] as String?) ?? 'adaptive',
        appliedAlgorithms: ((json['applied_algorithms'] as List?) ?? [])
            .map((e) => e.toString())
            .toList(),
        device: (json['device'] as String?) ?? 'cpu',
        preFusionCount: (json['pre_fusion_count'] as num?)?.toInt(),
        suppressedDuplicatesCount: (json['suppressed_duplicates_count'] as num?)
            ?.toInt(),
      );

  final String requestedProfile;
  final String selectedStrategy;
  final int inferenceResolution;
  final bool tiledInference;
  final int tilesProcessed;
  final String selectionReason;
  final String dipMode;
  final List<String> appliedAlgorithms;
  final String device;
  final int? preFusionCount;
  final int? suppressedDuplicatesCount;
}

class TimingsModel {
  const TimingsModel({
    required this.validation,
    required this.preprocessing,
    required this.inference,
    required this.fusion,
    required this.annotation,
    required this.encoding,
    required this.total,
  });

  factory TimingsModel.fromJson(Map<String, dynamic> json) => TimingsModel(
    validation: (json['validation'] as num?)?.toDouble() ?? 0,
    preprocessing: (json['preprocessing'] as num?)?.toDouble() ?? 0,
    inference: (json['inference'] as num?)?.toDouble() ?? 0,
    fusion: (json['fusion'] as num?)?.toDouble() ?? 0,
    annotation: (json['annotation'] as num?)?.toDouble() ?? 0,
    encoding: (json['encoding'] as num?)?.toDouble() ?? 0,
    total: (json['total'] as num?)?.toDouble() ?? 0,
  );

  final double validation;
  final double preprocessing;
  final double inference;
  final double fusion;
  final double annotation;
  final double encoding;
  final double total;
}

class DetectResponseModel {
  const DetectResponseModel({
    required this.success,
    required this.requestId,
    required this.apiVersion,
    required this.result,
    required this.processing,
    required this.imageInformation,
    required this.quality,
    required this.timingsMs,
    this.annotatedImage,
    this.enhancedImage,
    this.originalImage,
    this.diagnosticTiles,
    this.diagnosticFusion,
    required this.warnings,
    this.isPreview = false,
  });

  factory DetectResponseModel.fromJson(
    Map<String, dynamic> json, {
    bool isPreview = false,
  }) {
    final rawImgs = json['images'];
    final imgs = rawImgs is Map
        ? Map<String, dynamic>.from(rawImgs)
        : const <String, dynamic>{};
    EncodedImageModel? parseImg(String key) {
      final v = imgs[key];
      return v is Map
          ? EncodedImageModel.fromJson(Map<String, dynamic>.from(v))
          : null;
    }

    return DetectResponseModel(
      success: (json['success'] as bool?) ?? true,
      requestId: (json['request_id'] as String?) ?? '',
      apiVersion: (json['api_version'] as String?) ?? 'v1',
      result: DetectionResultBlockModel.fromJson(
        json['result'] as Map<String, dynamic>,
      ),
      processing: ProcessingInfoModel.fromJson(
        json['processing'] as Map<String, dynamic>,
      ),
      imageInformation: ImageInformationModel.fromJson(
        json['image_information'] as Map<String, dynamic>,
      ),
      quality: QualityMetricsModel.fromJson(
        json['quality'] as Map<String, dynamic>,
      ),
      timingsMs: TimingsModel.fromJson(
        json['timings_ms'] as Map<String, dynamic>,
      ),
      annotatedImage: parseImg('annotated'),
      enhancedImage: parseImg('enhanced'),
      originalImage: parseImg('original'),
      diagnosticTiles: parseImg('diagnostic_tiles'),
      diagnosticFusion: parseImg('diagnostic_fusion'),
      warnings: ((json['warnings'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      isPreview: isPreview,
    );
  }

  final bool success;
  final String requestId;
  final String apiVersion;
  final DetectionResultBlockModel result;
  final ProcessingInfoModel processing;
  final ImageInformationModel imageInformation;
  final QualityMetricsModel quality;
  final TimingsModel timingsMs;
  final EncodedImageModel? annotatedImage;
  final EncodedImageModel? enhancedImage;
  final EncodedImageModel? originalImage;
  final EncodedImageModel? diagnosticTiles;
  final EncodedImageModel? diagnosticFusion;
  final List<String> warnings;
  final bool isPreview;
}
