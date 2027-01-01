import 'detection_models.dart';

class HistogramModel {
  const HistogramModel({
    required this.channel,
    required this.bins,
    required this.totalPixels,
    required this.counts,
    required this.normalized,
    required this.mean,
    required this.std,
  });

  factory HistogramModel.fromJson(Map<String, dynamic> json) => HistogramModel(
    channel: (json['channel'] as String?) ?? 'grayscale',
    bins: (json['bins'] as num).toInt(),
    totalPixels: (json['total_pixels'] as num).toInt(),
    counts: ((json['counts'] as List?) ?? [])
        .map((e) => (e as num).toInt())
        .toList(),
    normalized: ((json['normalized'] as List?) ?? [])
        .map((e) => (e as num).toDouble())
        .toList(),
    mean: (json['mean'] as num).toDouble(),
    std: (json['std'] as num).toDouble(),
  );

  final String channel;
  final int bins;
  final int totalPixels;
  final List<int> counts;
  final List<double> normalized;
  final double mean;
  final double std;
}

class CompareResponseModel {
  const CompareResponseModel({
    required this.requestId,
    required this.lockedStrategy,
    required this.controlledSameSize,
    required this.inferenceResolution,
    required this.tiledInference,
    required this.tilesProcessed,
    required this.dipMode,
    required this.appliedAlgorithms,
    required this.originalCount,
    required this.enhancedCount,
    required this.countDifference,
    required this.originalConfidenceStats,
    required this.enhancedConfidenceStats,
    this.meanConfidenceDifference,
    required this.originalQuality,
    required this.enhancedQuality,
    required this.totalTimeMs,
    this.originalAnnotated,
    this.enhancedAnnotated,
    this.sideBySide,
    required this.warnings,
    required this.note,
  });

  factory CompareResponseModel.fromJson(Map<String, dynamic> json) {
    final rawImgs = json['images'];
    final imgs = rawImgs is Map
        ? Map<String, dynamic>.from(rawImgs)
        : const <String, dynamic>{};
    EncodedImageModel? parseImg(String k) {
      final v = imgs[k];
      return v is Map
          ? EncodedImageModel.fromJson(Map<String, dynamic>.from(v))
          : null;
    }

    final rawTimings = json['timings_ms'];
    final timings = rawTimings is Map
        ? Map<String, dynamic>.from(rawTimings)
        : const <String, dynamic>{};
    return CompareResponseModel(
      requestId: (json['request_id'] as String?) ?? '',
      lockedStrategy: (json['locked_strategy'] as String?) ?? 'global',
      controlledSameSize: (json['controlled_same_size'] as bool?) ?? true,
      inferenceResolution:
          (json['inference_resolution'] as num?)?.toInt() ?? 640,
      tiledInference: (json['tiled_inference'] as bool?) ?? false,
      tilesProcessed: (json['tiles_processed'] as num?)?.toInt() ?? 0,
      dipMode: (json['dip_mode'] as String?) ?? 'adaptive',
      appliedAlgorithms: ((json['applied_algorithms'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      originalCount: (json['original_count'] as num).toInt(),
      enhancedCount: (json['enhanced_count'] as num).toInt(),
      countDifference: (json['count_difference'] as num).toInt(),
      originalConfidenceStats: ConfidenceStatsModel.fromJson(
        (json['original_confidence_statistics'] as Map<String, dynamic>?) ??
            const {},
      ),
      enhancedConfidenceStats: ConfidenceStatsModel.fromJson(
        (json['enhanced_confidence_statistics'] as Map<String, dynamic>?) ??
            const {},
      ),
      meanConfidenceDifference: (json['mean_confidence_difference'] as num?)
          ?.toDouble(),
      originalQuality: QualityMetricsModel.fromJson(
        json['original_quality'] as Map<String, dynamic>,
      ),
      enhancedQuality: QualityMetricsModel.fromJson(
        json['enhanced_quality'] as Map<String, dynamic>,
      ),
      totalTimeMs: (timings['total'] as num?)?.toDouble() ?? 0,
      originalAnnotated: parseImg('original_annotated'),
      enhancedAnnotated: parseImg('enhanced_annotated'),
      sideBySide: parseImg('side_by_side'),
      warnings: ((json['warnings'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      note: (json['note'] as String?) ?? 'Detection count and confidence differences do not independently establish accuracy.',
    );
  }

  final String requestId;
  final String lockedStrategy;
  final bool controlledSameSize;
  final int inferenceResolution;
  final bool tiledInference;
  final int tilesProcessed;
  final String dipMode;
  final List<String> appliedAlgorithms;
  final int originalCount;
  final int enhancedCount;
  final int countDifference;
  final ConfidenceStatsModel originalConfidenceStats;
  final ConfidenceStatsModel enhancedConfidenceStats;
  final double? meanConfidenceDifference;
  final QualityMetricsModel originalQuality;
  final QualityMetricsModel enhancedQuality;
  final double totalTimeMs;
  final EncodedImageModel? originalAnnotated;
  final EncodedImageModel? enhancedAnnotated;
  final EncodedImageModel? sideBySide;
  final List<String> warnings;
  final String note;
}

class PreprocessResponseModel {
  const PreprocessResponseModel({
    required this.requestId,
    required this.dipMode,
    required this.appliedAlgorithms,
    required this.originalQuality,
    required this.enhancedQuality,
    required this.totalProcessingTimeMs,
    this.originalHistogram,
    this.enhancedHistogram,
    this.enhancedImage,
    this.grayscaleImage,
    this.cannyEdgeImage,
    this.morphEdgeImage,
    required this.warnings,
  });

  factory PreprocessResponseModel.fromJson(Map<String, dynamic> json) {
    final rawImgs = json['images'];
    final imgs = rawImgs is Map
        ? Map<String, dynamic>.from(rawImgs)
        : const <String, dynamic>{};
    EncodedImageModel? parseImg(String k) {
      final v = imgs[k];
      return v is Map
          ? EncodedImageModel.fromJson(Map<String, dynamic>.from(v))
          : null;
    }

    final rawHists = json['histograms'];
    final hists = rawHists is Map ? Map<String, dynamic>.from(rawHists) : null;
    HistogramModel? parseGrayHist(String which) {
      final rawPair = hists?[which];
      final pair = rawPair is Map ? Map<String, dynamic>.from(rawPair) : null;
      final rawG = pair?['grayscale'];
      return rawG is Map
          ? HistogramModel.fromJson(Map<String, dynamic>.from(rawG))
          : null;
    }

    return PreprocessResponseModel(
      requestId: (json['request_id'] as String?) ?? '',
      dipMode: (json['dip_mode'] as String?) ?? 'adaptive',
      appliedAlgorithms: ((json['applied_algorithms'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
      originalQuality: QualityMetricsModel.fromJson(
        json['original_quality'] as Map<String, dynamic>,
      ),
      enhancedQuality: QualityMetricsModel.fromJson(
        json['enhanced_quality'] as Map<String, dynamic>,
      ),
      totalProcessingTimeMs:
          (json['total_processing_time_ms'] as num?)?.toDouble() ?? 0,
      originalHistogram: parseGrayHist('original'),
      enhancedHistogram: parseGrayHist('enhanced'),
      enhancedImage: parseImg('enhanced'),
      grayscaleImage: parseImg('grayscale'),
      cannyEdgeImage: parseImg('canny_edges'),
      morphEdgeImage: parseImg('morphological_edges'),
      warnings: ((json['warnings'] as List?) ?? [])
          .map((e) => e.toString())
          .toList(),
    );
  }

  final String requestId;
  final String dipMode;
  final List<String> appliedAlgorithms;
  final QualityMetricsModel originalQuality;
  final QualityMetricsModel enhancedQuality;
  final double totalProcessingTimeMs;
  final HistogramModel? originalHistogram;
  final HistogramModel? enhancedHistogram;
  final EncodedImageModel? enhancedImage;
  final EncodedImageModel? grayscaleImage;
  final EncodedImageModel? cannyEdgeImage;
  final EncodedImageModel? morphEdgeImage;
  final List<String> warnings;
}
