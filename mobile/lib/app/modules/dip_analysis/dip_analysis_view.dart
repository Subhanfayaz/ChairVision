import 'dart:typed_data';

import 'package:fl_chart/fl_chart.dart';
import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/network/api_exception.dart';
import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/models/analysis_models.dart';
import '../../data/services/chairvision_api_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../shared/widgets/common_widgets.dart';
import '../home/scan_actions.dart';

class DipAnalysisView extends StatefulWidget {
  const DipAnalysisView({super.key});

  @override
  State<DipAnalysisView> createState() => _DipAnalysisViewState();
}

class _DipAnalysisViewState extends State<DipAnalysisView> {
  final _session = Get.find<ScanSessionService>();
  final _api = Get.find<ChairVisionApiService>();

  late String _mode = _session.dipMode.value;
  bool _isLoading = false;
  String? _error;
  int _imageTab = 0; // 0 enh, 1 orig, 2 gray, 3 canny, 4 morph

  Uint8List? _enhBytes;
  Uint8List? _grayBytes;
  Uint8List? _cannyBytes;
  Uint8List? _morphBytes;

  @override
  void initState() {
    super.initState();
    final existing = _session.lastPreprocessing.value;
    if (existing != null) {
      _decodeAll(existing);
    } else if (_session.preparedImage.value != null &&
        _session.preparedImage.value!.filePath != 'preview_asset') {
      WidgetsBinding.instance.addPostFrameCallback((_) => _runDip());
    }
  }

  void _decodeAll(PreprocessResponseModel p) {
    _enhBytes = p.enhancedImage?.decodeBytes();
    _grayBytes = p.grayscaleImage?.decodeBytes();
    _cannyBytes = p.cannyEdgeImage?.decodeBytes();
    _morphBytes = p.morphEdgeImage?.decodeBytes();
  }

  Future<void> _runDip() async {
    final prep = _session.preparedImage.value;
    if (prep == null || prep.filePath == 'preview_asset') return;
    setState(() {
      _isLoading = true;
      _error = null;
    });
    try {
      final res = await _api.preprocessImage(
        filePath: prep.filePath,
        mode: _mode,
        includeEnhancedImage: true,
        includeEdgeImages: true,
        includeHistograms: true,
        outputFormat: 'jpeg',
      );
      _session.lastPreprocessing.value = res;
      _decodeAll(res);
    } on ApiException catch (e) {
      _error = e.message;
    } catch (e) {
      _error = e.toString();
    } finally {
      if (mounted) setState(() => _isLoading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final prep = _session.preparedImage.value;
    if (prep == null || prep.filePath == 'preview_asset') {
      return Scaffold(
        appBar: AppBar(title: const Text('DIP Analysis Lab')),
        body: EmptyStateView(
          icon: Icons.biotech_rounded,
          title: 'Digital Image Processing Lab',
          message: 'Select a classroom photograph to inspect CLAHE, gamma correction, bilateral/Gaussian filters, Canny edges, morphological refinement, and histograms.',
          actionLabel: 'Select Photograph',
          onAction: ScanActions.pickFromGallery,
        ),
      );
    }

    final origBytes = _session.selectedImageBytes.value;

    return Scaffold(
      appBar: AppBar(
        title: const Text('DIP Analysis Lab'),
        actions: [
          IconButton(
            tooltip: 'Select new photo',
            onPressed: ScanActions.pickFromGallery,
            icon: const Icon(Icons.photo_library_outlined),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          Wrap(
            spacing: 8,
            runSpacing: 6,
            children: ['adaptive', 'balanced', 'low_light', 'original'].map((
              m,
            ) {
              return ChoiceChip(
                label: Text(AppFormatters.modeLabel(m)),
                selected: _mode == m,
                onSelected: (_) {
                  setState(() => _mode = m);
                  _runDip();
                },
              );
            }).toList(),
          ),
          const SizedBox(height: AppSpacing.md),
          if (_isLoading)
            const Padding(
              padding: EdgeInsets.all(AppSpacing.xxxl),
              child: Center(child: CircularProgressIndicator()),
            )
          else if (_error != null)
            ErrorStateView(
              title: 'DIP Analysis Failed',
              message: _error!,
              onRetry: _runDip,
            )
          else
            Obx(() {
              final res = _session.lastPreprocessing.value;
              if (res == null) {
                return Center(
                  child: FilledButton(
                    onPressed: _runDip,
                    child: const Text('Run DIP Pipeline'),
                  ),
                );
              }
              final active = switch (_imageTab) {
                1 => origBytes,
                2 => _grayBytes,
                3 => _cannyBytes,
                4 => _morphBytes,
                _ => _enhBytes,
              };
              return Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: SegmentedButton<int>(
                      segments: const [
                        ButtonSegment(value: 0, label: Text('Enhanced')),
                        ButtonSegment(value: 1, label: Text('Original')),
                        ButtonSegment(value: 2, label: Text('Grayscale')),
                        ButtonSegment(value: 3, label: Text('Canny')),
                        ButtonSegment(value: 4, label: Text('Morph')),
                      ],
                      selected: {_imageTab},
                      onSelectionChanged: (s) =>
                          setState(() => _imageTab = s.first),
                    ),
                  ),
                  const SizedBox(height: AppSpacing.sm),
                  if (active != null)
                    ClipRRect(
                      borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                      child: Container(
                        color: Colors.black,
                        constraints: const BoxConstraints(maxHeight: 280),
                        width: double.infinity,
                        child: Image.memory(active, fit: BoxFit.contain),
                      ),
                    ),
                  const SizedBox(height: AppSpacing.lg),
                  const SectionHeader(title: 'Before vs. After Metrics'),
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(AppSpacing.md),
                      child: Column(
                        children: [
                          _metricRow(
                            'Luminance (μ)',
                            '${res.originalQuality.meanLuminance.toStringAsFixed(1)} → ${res.enhancedQuality.meanLuminance.toStringAsFixed(1)}',
                          ),
                          _metricRow(
                            'Contrast (σ)',
                            '${res.originalQuality.contrastStd.toStringAsFixed(1)} → ${res.enhancedQuality.contrastStd.toStringAsFixed(1)}',
                          ),
                          _metricRow(
                            'Sharpness (Lap)',
                            '${res.originalQuality.sharpnessLaplacianVar.toStringAsFixed(1)} → ${res.enhancedQuality.sharpnessLaplacianVar.toStringAsFixed(1)}',
                          ),
                          _metricRow(
                            'Noise (σ L1)',
                            '${res.originalQuality.noiseSigma.toStringAsFixed(2)} → ${res.enhancedQuality.noiseSigma.toStringAsFixed(2)}',
                          ),
                          _metricRow(
                            'DIP Duration',
                            AppFormatters.millis(res.totalProcessingTimeMs),
                          ),
                        ],
                      ),
                    ),
                  ),
                  if (res.originalHistogram != null &&
                      res.enhancedHistogram != null) ...[
                    const SizedBox(height: AppSpacing.lg),
                    const SectionHeader(
                      title: 'Brightness Histogram (Original vs Enhanced)',
                    ),
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(AppSpacing.md),
                        child: SizedBox(
                          height: 180,
                          child: _HistogramChart(
                            original: res.originalHistogram!,
                            enhanced: res.enhancedHistogram!,
                          ),
                        ),
                      ),
                    ),
                  ],
                  const SizedBox(height: AppSpacing.lg),
                  const SectionHeader(title: 'Applied Algorithms'),
                  for (final alg in res.appliedAlgorithms) ...[
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(AppSpacing.md),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              AppFormatters.algorithmLabel(alg),
                              style: const TextStyle(
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            const SizedBox(height: 4),
                            Text(
                              AppFormatters.algorithmExplanation(alg),
                              style: Theme.of(context).textTheme.bodySmall,
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: AppSpacing.sm),
                  ],
                ],
              );
            }),
        ],
      ),
    );
  }

  Widget _metricRow(String k, String v) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 4),
    child: Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(k),
        Text(v, style: const TextStyle(fontWeight: FontWeight.w700)),
      ],
    ),
  );
}

class _HistogramChart extends StatelessWidget {
  const _HistogramChart({required this.original, required this.enhanced});

  final HistogramModel original;
  final HistogramModel enhanced;

  @override
  Widget build(BuildContext context) {
    // Downsample 256 bins into 64 clean points for smooth mobile rendering.
    List<FlSpot> toSpots(List<double> norm) {
      final spots = <FlSpot>[];
      const step = 4;
      for (var i = 0; i < norm.length; i += step) {
        var sum = 0.0;
        var count = 0;
        for (var j = i; j < i + step && j < norm.length; j++) {
          sum += norm[j];
          count++;
        }
        spots.add(FlSpot(i.toDouble(), (sum / count) * 100.0));
      }
      return spots;
    }

    return LineChart(
      LineChartData(
        gridData: const FlGridData(show: true, drawVerticalLine: false),
        titlesData: const FlTitlesData(
          topTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
          rightTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
          leftTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
          bottomTitles: AxisTitles(
            sideTitles: SideTitles(
              showTitles: true,
              interval: 64,
              reservedSize: 22,
            ),
          ),
        ),
        borderData: FlBorderData(show: false),
        lineBarsData: [
          LineChartBarData(
            spots: toSpots(original.normalized),
            isCurved: true,
            color: AppColors.lightSecondaryText,
            barWidth: 2,
            dotData: const FlDotData(show: false),
          ),
          LineChartBarData(
            spots: toSpots(enhanced.normalized),
            isCurved: true,
            color: Theme.of(context).colorScheme.primary,
            barWidth: 2.5,
            dotData: const FlDotData(show: false),
          ),
        ],
      ),
    );
  }
}
