import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/network/api_exception.dart';
import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/models/analysis_models.dart';
import '../../data/services/chairvision_api_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';

class ComparisonView extends StatefulWidget {
  const ComparisonView({super.key});

  @override
  State<ComparisonView> createState() => _ComparisonViewState();
}

class _ComparisonViewState extends State<ComparisonView> {
  final _session = Get.find<ScanSessionService>();
  final _api = Get.find<ChairVisionApiService>();

  bool _isLoading = false;
  String? _error;
  int _tab = 0; // 0 = Side-by-side, 1 = Original, 2 = Enhanced
  Uint8List? _origBytes;
  Uint8List? _enhBytes;
  Uint8List? _sbsBytes;

  @override
  void initState() {
    super.initState();
    final existing = _session.lastComparison.value;
    if (existing != null) {
      _decodeImages(existing);
    } else if (_session.preparedImage.value != null &&
        _session.preparedImage.value!.filePath != 'preview_asset') {
      WidgetsBinding.instance.addPostFrameCallback((_) => _runComparison());
    }
  }

  void _decodeImages(CompareResponseModel c) {
    _origBytes = c.originalAnnotated?.decodeBytes();
    _enhBytes = c.enhancedAnnotated?.decodeBytes();
    _sbsBytes = c.sideBySide?.decodeBytes();
  }

  Future<void> _runComparison() async {
    final prep = _session.preparedImage.value;
    if (prep == null || prep.filePath == 'preview_asset') return;
    setState(() {
      _isLoading = true;
      _error = null;
    });
    try {
      final res = await _api.compareDetections(
        filePath: prep.filePath,
        profile: _session.profile.value,
        mode: _session.dipMode.value,
        confidence: _session.confidence.value,
        iou: _session.iou.value,
        sameSize: true,
        includeImages: true,
        outputFormat: _session.outputFormat.value,
      );
      _session.lastComparison.value = res;
      _decodeImages(res);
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
        appBar: AppBar(title: const Text('Original vs. Enhanced')),
        body: EmptyStateView(
          icon: Icons.compare_rounded,
          title: 'Select a Live Classroom Photo',
          message: 'Capture or choose a photograph to compare original vs. DIP-enhanced detection with a locked strategy.',
          actionLabel: 'Open Camera',
          onAction: () => Get.toNamed(AppRoutes.camera),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Original vs. Enhanced'),
        actions: [
          IconButton(
            tooltip: 'Re-run comparison',
            onPressed: _isLoading ? null : _runComparison,
            icon: const Icon(Icons.refresh_rounded),
          ),
        ],
      ),
      body: _isLoading
          ? const Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 12),
                  Text('Running locked comparison...'),
                ],
              ),
            )
          : _error != null
          ? ErrorStateView(
              title: 'Comparison Failed',
              message: _error!,
              onRetry: _runComparison,
            )
          : Obx(() {
              final c = _session.lastComparison.value;
              if (c == null) {
                return Center(
                  child: FilledButton(
                    onPressed: _runComparison,
                    child: const Text('Run Comparison'),
                  ),
                );
              }
              final activeBytes = switch (_tab) {
                1 => _origBytes,
                2 => _enhBytes,
                _ => _sbsBytes ?? _enhBytes,
              };
              return ListView(
                padding: const EdgeInsets.all(AppSpacing.lg),
                children: [
                  Container(
                    padding: const EdgeInsets.all(AppSpacing.md),
                    decoration: BoxDecoration(
                      color: AppColors.info.withValues(alpha: 0.12),
                      borderRadius: BorderRadius.circular(AppSpacing.radiusMd),
                    ),
                    child: const Text(
                      'Detection count and confidence differences do not independently establish accuracy.',
                      style: TextStyle(
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(height: AppSpacing.md),
                  SegmentedButton<int>(
                    segments: const [
                      ButtonSegment(value: 0, label: Text('Side-by-Side')),
                      ButtonSegment(value: 1, label: Text('Original')),
                      ButtonSegment(value: 2, label: Text('Enhanced')),
                    ],
                    selected: {_tab},
                    onSelectionChanged: (s) => setState(() => _tab = s.first),
                  ),
                  const SizedBox(height: AppSpacing.sm),
                  if (activeBytes != null)
                    ClipRRect(
                      borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                      child: Image.memory(activeBytes, fit: BoxFit.contain),
                    ),
                  const SizedBox(height: AppSpacing.md),
                  Row(
                    children: [
                      Expanded(
                        child: MetricCard(
                          label: 'Original Count',
                          value: '${c.originalCount}',
                          subtitle:
                              'Conf: ${AppFormatters.percent(c.originalConfidenceStats.mean)}',
                        ),
                      ),
                      const SizedBox(width: AppSpacing.sm),
                      Expanded(
                        child: MetricCard(
                          label: 'Enhanced Count',
                          value: '${c.enhancedCount}',
                          subtitle:
                              'Conf: ${AppFormatters.percent(c.enhancedConfidenceStats.mean)}',
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: AppSpacing.sm),
                  Row(
                    children: [
                      Expanded(
                        child: MetricCard(
                          label: 'Count Diff',
                          value: AppFormatters.signedInt(c.countDifference),
                          subtitle:
                              'Locked: ${c.lockedStrategy}/${c.inferenceResolution}',
                        ),
                      ),
                      const SizedBox(width: AppSpacing.sm),
                      Expanded(
                        child: MetricCard(
                          label: 'Mean Conf Diff',
                          value: AppFormatters.signedPercent(
                            c.meanConfidenceDifference,
                          ),
                          subtitle: AppFormatters.millis(c.totalTimeMs),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: AppSpacing.lg),
                  const SectionHeader(title: 'Image Quality Shift'),
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(AppSpacing.md),
                      child: Column(
                        children: [
                          _kvRow(
                            'Mean Luminance',
                            '${c.originalQuality.meanLuminance.toStringAsFixed(1)} → ${c.enhancedQuality.meanLuminance.toStringAsFixed(1)}',
                          ),
                          _kvRow(
                            'Contrast (std)',
                            '${c.originalQuality.contrastStd.toStringAsFixed(1)} → ${c.enhancedQuality.contrastStd.toStringAsFixed(1)}',
                          ),
                          _kvRow(
                            'Sharpness (Lap)',
                            '${c.originalQuality.sharpnessLaplacianVar.toStringAsFixed(1)} → ${c.enhancedQuality.sharpnessLaplacianVar.toStringAsFixed(1)}',
                          ),
                          _kvRow(
                            'Noise (σ)',
                            '${c.originalQuality.noiseSigma.toStringAsFixed(2)} → ${c.enhancedQuality.noiseSigma.toStringAsFixed(2)}',
                          ),
                          const Divider(),
                          Align(
                            alignment: Alignment.centerLeft,
                            child: Text(
                              'Applied DIP: ${c.appliedAlgorithms.map(AppFormatters.algorithmLabel).join(', ')}',
                              style: const TextStyle(
                                fontSize: 12.5,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              );
            }),
    );
  }

  Widget _kvRow(String label, String value) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 4),
    child: Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(label),
        Text(value, style: const TextStyle(fontWeight: FontWeight.w700)),
      ],
    ),
  );
}
