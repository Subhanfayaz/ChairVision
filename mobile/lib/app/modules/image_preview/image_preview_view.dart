import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';
import '../../shared/widgets/interactive_bbox_viewer.dart';
import '../home/scan_actions.dart';

class ImagePreviewView extends StatelessWidget {
  const ImagePreviewView({super.key});

  @override
  Widget build(BuildContext context) {
    final session = Get.find<ScanSessionService>();
    final theme = Theme.of(context);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Review Photograph'),
        actions: [
          IconButton(
            tooltip: 'Detection settings',
            onPressed: () => Get.toNamed(AppRoutes.detectionConfig),
            icon: const Icon(Icons.tune_rounded),
          ),
        ],
      ),
      body: Obx(() {
        final prep = session.preparedImage.value;
        final bytes = session.selectedImageBytes.value;
        if (prep == null || bytes == null) {
          return EmptyStateView(
            icon: Icons.image_not_supported_outlined,
            title: 'No Photograph Selected',
            message: 'Capture a classroom photo or pick one from your gallery.',
            actionLabel: 'Open Camera',
            onAction: () => Get.offNamed(AppRoutes.camera),
          );
        }

        final isDisconnected =
            session.connectionState.value ==
            BackendConnectionState.disconnected;

        return Column(
          children: [
            Expanded(
              child: Container(
                width: double.infinity,
                color: Colors.black,
                child: InteractiveBBoxViewer(imageBytes: bytes),
              ),
            ),
            SafeArea(
              top: false,
              child: Container(
                width: double.infinity,
                padding: const EdgeInsets.all(AppSpacing.lg),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surface,
                  border: Border(top: BorderSide(color: theme.dividerColor)),
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    if (isDisconnected)
                      Container(
                        margin: const EdgeInsets.only(bottom: AppSpacing.sm),
                        padding: const EdgeInsets.all(AppSpacing.sm),
                        decoration: BoxDecoration(
                          color: AppColors.warning.withValues(alpha: 0.14),
                          borderRadius: BorderRadius.circular(
                            AppSpacing.radiusSm,
                          ),
                        ),
                        child: const Row(
                          children: [
                            Icon(
                              Icons.warning_amber_rounded,
                              color: AppColors.warning,
                              size: 18,
                            ),
                            SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                'Backend is disconnected. Check Settings before analyzing.',
                                style: TextStyle(fontSize: 12.5),
                              ),
                            ),
                          ],
                        ),
                      ),
                    for (final w in prep.warnings)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 4),
                        child: Text(
                          '• $w',
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: AppColors.info,
                          ),
                        ),
                      ),
                    Wrap(
                      spacing: 8,
                      runSpacing: 6,
                      children: [
                        Chip(
                          avatar: const Icon(
                            Icons.aspect_ratio_rounded,
                            size: 16,
                          ),
                          label: Text(
                            AppFormatters.dimensions(prep.width, prep.height),
                          ),
                          visualDensity: VisualDensity.compact,
                        ),
                        Chip(
                          avatar: const Icon(Icons.storage_rounded, size: 16),
                          label: Text(AppFormatters.bytes(prep.fileSizeBytes)),
                          visualDensity: VisualDensity.compact,
                        ),
                        Chip(
                          avatar: const Icon(Icons.image_outlined, size: 16),
                          label: Text(prep.format),
                          visualDensity: VisualDensity.compact,
                        ),
                        Chip(
                          avatar: const Icon(Icons.tune_rounded, size: 16),
                          label: Text(
                            AppFormatters.profileLabel(session.profile.value),
                          ),
                          visualDensity: VisualDensity.compact,
                        ),
                      ],
                    ),
                    const SizedBox(height: AppSpacing.md),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: () => Get.toNamed(AppRoutes.processing),
                        icon: const Icon(Icons.document_scanner_rounded),
                        label: const Text('Analyze Chairs'),
                      ),
                    ),
                    const SizedBox(height: AppSpacing.sm),
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: () => Get.offNamed(AppRoutes.camera),
                            icon: const Icon(
                              Icons.camera_alt_outlined,
                              size: 18,
                            ),
                            label: const Text('Retake'),
                          ),
                        ),
                        const SizedBox(width: AppSpacing.sm),
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: ScanActions.pickFromGallery,
                            icon: const Icon(
                              Icons.photo_library_outlined,
                              size: 18,
                            ),
                            label: const Text('Replace'),
                          ),
                        ),
                      ],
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
}
