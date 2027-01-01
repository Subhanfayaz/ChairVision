import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/services/result_export_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';
import '../../shared/widgets/interactive_bbox_viewer.dart';

class ResultsView extends StatefulWidget {
  const ResultsView({super.key});

  @override
  State<ResultsView> createState() => _ResultsViewState();
}

class _ResultsViewState extends State<ResultsView> {
  final _session = Get.find<ScanSessionService>();
  final _exporter = Get.find<ResultExportService>();

  // 0 = Annotated backend image, 1 = Interactive boxes on original, 2 = Original
  int _viewMode = 0;
  bool _isSaving = false;

  Future<void> _saveImage(Uint8List bytes) async {
    setState(() => _isSaving = true);
    try {
      await _exporter.saveImageBytesToGallery(bytes);
      if (mounted) {
        Get.snackbar(
          'Saved',
          'Annotated result saved to your photo library.',
          snackPosition: SnackPosition.BOTTOM,
        );
      }
    } catch (e) {
      if (mounted) {
        Get.snackbar('Save Failed', '$e', snackPosition: SnackPosition.BOTTOM);
      }
    } finally {
      if (mounted) setState(() => _isSaving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Text('Detection Results'),
        actions: [
          IconButton(
            tooltip: 'Share summary',
            onPressed: () {
              final r = _session.lastDetection.value;
              if (r == null) return;
              final ann = _session.decodedAnnotatedBytes.value;
              if (ann != null) {
                _exporter.shareImageBytes(
                  ann,
                  summaryText: _exporter.buildTextSummary(r),
                  mimeType: r.annotatedImage?.mimeType ?? 'image/jpeg',
                );
              } else {
                _exporter.shareTextSummary(r);
              }
            },
            icon: const Icon(Icons.share_rounded),
          ),
        ],
      ),
      body: Obx(() {
        final r = _session.lastDetection.value;
        if (r == null) {
          return EmptyStateView(
            icon: Icons.chair_alt_outlined,
            title: 'No Detection Results',
            message:
                'Capture or select a classroom photograph to detect chairs.',
            actionLabel: 'Open Camera',
            onAction: () => Get.toNamed(AppRoutes.camera),
          );
        }

        final origBytes = _session.selectedImageBytes.value;
        final annBytes = _session.decodedAnnotatedBytes.value;
        final displayBytes = switch (_viewMode) {
          0 => annBytes ?? origBytes,
          1 => origBytes,
          _ => origBytes,
        };
        final confStats = r.result.confidenceStatistics;
        final proc = r.processing;

        return ListView(
          padding: const EdgeInsets.all(AppSpacing.lg),
          children: [
            if (r.isPreview)
              Container(
                margin: const EdgeInsets.only(bottom: AppSpacing.md),
                padding: const EdgeInsets.all(AppSpacing.md),
                decoration: BoxDecoration(
                  color: AppColors.info.withValues(alpha: 0.14),
                  borderRadius: BorderRadius.circular(AppSpacing.radiusMd),
                ),
                child: const Row(
                  children: [
                    Icon(
                      Icons.science_rounded,
                      color: AppColors.info,
                      size: 18,
                    ),
                    SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        'Preview Mode — showing bundled Phase 5 fixture, not a live scan.',
                        style: TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            // Primary hero count card
            Card(
              color: theme.colorScheme.primaryContainer.withValues(alpha: 0.7),
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.xl),
                child: Row(
                  children: [
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'TOTAL CHAIRS DETECTED',
                            style: theme.textTheme.labelMedium?.copyWith(
                              color: theme.colorScheme.primary,
                              fontWeight: FontWeight.w700,
                              letterSpacing: 0.8,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            '${r.result.totalChairs}',
                            style: theme.textTheme.displayMedium?.copyWith(
                              fontWeight: FontWeight.w800,
                              color: theme.colorScheme.primary,
                            ),
                          ),
                          Text(
                            'Mean confidence: ${AppFormatters.percent(confStats.mean)} (not accuracy)',
                            style: theme.textTheme.bodySmall,
                          ),
                        ],
                      ),
                    ),
                    Icon(
                      Icons.chair_alt_rounded,
                      size: 56,
                      color: theme.colorScheme.primary.withValues(alpha: 0.75),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            if (r.result.totalChairs == 0)
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(AppSpacing.lg),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'No chairs were detected in this photograph.',
                        style: TextStyle(fontWeight: FontWeight.w700),
                      ),
                      const SizedBox(height: 6),
                      const Text(
                        '• Improve framing so chairs are clearly visible.\n'
                        '• Ensure adequate lighting or try Low Light DIP mode.\n'
                        '• Try High Accuracy profile for dense/distant rooms.',
                      ),
                    ],
                  ),
                ),
              ),
            if (displayBytes != null) ...[
              const SizedBox(height: AppSpacing.md),
              SegmentedButton<int>(
                segments: [
                  ButtonSegment(
                    value: 0,
                    label: const Text('Detected'),
                    enabled: annBytes != null,
                  ),
                  const ButtonSegment(value: 1, label: Text('Interactive')),
                  const ButtonSegment(value: 2, label: Text('Original')),
                ],
                selected: {_viewMode == 0 && annBytes == null ? 1 : _viewMode},
                onSelectionChanged: (s) => setState(() => _viewMode = s.first),
              ),
              const SizedBox(height: AppSpacing.sm),
              ClipRRect(
                borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                child: Container(
                  height: 290,
                  color: Colors.black,
                  child: InteractiveBBoxViewer(
                    imageBytes: displayBytes,
                    detections: r.result.detections,
                    originalWidth: r.imageInformation.originalWidth,
                    originalHeight: r.imageInformation.originalHeight,
                    showOverlays:
                        _viewMode == 1 || (_viewMode == 0 && annBytes == null),
                    selectedChairId: _session.selectedChairId.value,
                    onChairSelected: (d) =>
                        _session.selectedChairId.value = d.id,
                  ),
                ),
              ),
              Align(
                alignment: Alignment.centerRight,
                child: TextButton.icon(
                  onPressed: () => Get.toNamed(AppRoutes.imageViewer),
                  icon: const Icon(Icons.fullscreen_rounded, size: 18),
                  label: const Text('Full Screen'),
                ),
              ),
            ],
            // Metrics grid
            GridView.count(
              crossAxisCount: 2,
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              crossAxisSpacing: AppSpacing.sm,
              mainAxisSpacing: AppSpacing.sm,
              childAspectRatio: 1.9,
              children: [
                MetricCard(
                  label: 'Processing Time',
                  value: AppFormatters.millis(r.timingsMs.total),
                  icon: Icons.timer_outlined,
                ),
                MetricCard(
                  label: 'Conf Min / Max',
                  value:
                      '${AppFormatters.percent(confStats.minimum, decimals: 0)} / ${AppFormatters.percent(confStats.maximum, decimals: 0)}',
                  icon: Icons.bar_chart_rounded,
                ),
                MetricCard(
                  label: 'Strategy',
                  value:
                      '${proc.selectedStrategy.toUpperCase()} (${proc.inferenceResolution})',
                  subtitle: proc.tiledInference
                      ? '${proc.tilesProcessed} tiles'
                      : 'Global',
                  icon: Icons.grid_view_rounded,
                ),
                MetricCard(
                  label: 'Device & DIP',
                  value: proc.device.toUpperCase(),
                  subtitle: AppFormatters.modeLabel(proc.dipMode),
                  icon: Icons.memory_rounded,
                ),
              ],
            ),
            if (r.warnings.isNotEmpty) ...[
              const SizedBox(height: AppSpacing.md),
              Card(
                color: AppColors.warning.withValues(alpha: 0.12),
                child: Padding(
                  padding: const EdgeInsets.all(AppSpacing.md),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Notices',
                        style: TextStyle(
                          fontWeight: FontWeight.w700,
                          color: AppColors.warning,
                        ),
                      ),
                      const SizedBox(height: 4),
                      for (final w in r.warnings)
                        Text('• $w', style: const TextStyle(fontSize: 12.5)),
                    ],
                  ),
                ),
              ),
            ],
            const SizedBox(height: AppSpacing.lg),
            // Actions
            Card(
              child: Column(
                children: [
                  ListTile(
                    leading: const Icon(Icons.list_alt_rounded),
                    title: const Text('Detection Details'),
                    subtitle: Text('${r.result.totalChairs} numbered item(s)'),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: () => Get.toNamed(AppRoutes.detectionDetails),
                  ),
                  const Divider(height: 1),
                  ListTile(
                    leading: const Icon(Icons.compare_rounded),
                    title: const Text('Compare Original vs. Enhanced'),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: r.isPreview
                        ? null
                        : () => Get.toNamed(AppRoutes.comparison),
                  ),
                  const Divider(height: 1),
                  ListTile(
                    leading: const Icon(Icons.biotech_rounded),
                    title: const Text('DIP Analysis Lab'),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: r.isPreview
                        ? null
                        : () => Get.toNamed(AppRoutes.dipAnalysis),
                  ),
                ],
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            Row(
              children: [
                if (annBytes != null)
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: _isSaving ? null : () => _saveImage(annBytes),
                      icon: const Icon(Icons.download_rounded, size: 18),
                      label: Text(_isSaving ? 'Saving...' : 'Save Image'),
                    ),
                  ),
                if (annBytes != null) const SizedBox(width: AppSpacing.sm),
                Expanded(
                  child: FilledButton.icon(
                    onPressed: () => Get.offAllNamed(AppRoutes.main),
                    icon: const Icon(Icons.camera_alt_rounded, size: 18),
                    label: const Text('New Scan'),
                  ),
                ),
              ],
            ),
          ],
        );
      }),
    );
  }
}
