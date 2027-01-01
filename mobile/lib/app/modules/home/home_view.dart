import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/services/scan_session_service.dart';
import '../../data/services/settings_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/chairvision_logo.dart';
import '../../shared/widgets/common_widgets.dart';
import 'scan_actions.dart';

class HomeView extends StatelessWidget {
  const HomeView({super.key, required this.onNavigateTab});

  final ValueChanged<int> onNavigateTab;

  @override
  Widget build(BuildContext context) {
    final session = Get.find<ScanSessionService>();
    final settings = Get.find<SettingsService>();
    final theme = Theme.of(context);
    final secondary = theme.brightness == Brightness.dark
        ? AppColors.darkSecondaryText
        : AppColors.lightSecondaryText;

    return Scaffold(
      appBar: AppBar(
        title: const Row(
          children: [
            ChairVisionLogo(size: 32),
            SizedBox(width: 10),
            Text('ChairVision'),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'Refresh connection',
            onPressed: ScanActions.checkBackendConnectivity,
            icon: const Icon(Icons.refresh_rounded),
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: ScanActions.checkBackendConnectivity,
        child: ListView(
          padding: const EdgeInsets.all(AppSpacing.lg),
          children: [
            Obx(
              () => Wrap(
                spacing: 8,
                runSpacing: 8,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  BackendStatusBadge(
                    state: session.connectionState.value,
                    device: session.health.value?.model.device,
                  ),
                  if (settings.previewModeEnabled.value)
                    Chip(
                      label: const Text('Preview Mode'),
                      avatar: const Icon(Icons.science_outlined, size: 16),
                      visualDensity: VisualDensity.compact,
                    ),
                ],
              ),
            ),
            const SizedBox(height: AppSpacing.lg),
            Card(
              color: theme.colorScheme.primaryContainer.withValues(alpha: 0.65),
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.xl),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Scan your classroom.',
                      style: theme.textTheme.headlineSmall?.copyWith(
                        fontWeight: FontWeight.w800,
                        letterSpacing: -0.4,
                      ),
                    ),
                    const SizedBox(height: AppSpacing.sm),
                    Text(
                      'Detect, count and analyze chairs with intelligent Digital Image Processing and YOLO11n.',
                      style: theme.textTheme.bodyMedium?.copyWith(
                        color: secondary,
                      ),
                    ),
                    const SizedBox(height: AppSpacing.xl),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: () => Get.toNamed(AppRoutes.camera),
                        icon: const Icon(Icons.camera_alt_rounded),
                        label: const Text('Capture Classroom Photo'),
                      ),
                    ),
                    const SizedBox(height: AppSpacing.sm),
                    SizedBox(
                      width: double.infinity,
                      child: OutlinedButton.icon(
                        onPressed: ScanActions.pickFromGallery,
                        icon: const Icon(Icons.photo_library_rounded),
                        label: const Text('Select from Gallery'),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: AppSpacing.xl),
            const SectionHeader(title: 'Current Configuration'),
            Obx(
              () => Row(
                children: [
                  Expanded(
                    child: InkWell(
                      borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                      onTap: () => Get.toNamed(AppRoutes.detectionConfig),
                      child: MetricCard(
                        label: 'Detection Profile',
                        value: AppFormatters.profileLabel(
                          session.profile.value,
                        ),
                        icon: Icons.tune_rounded,
                        subtitle: 'Tap to configure',
                      ),
                    ),
                  ),
                  const SizedBox(width: AppSpacing.md),
                  Expanded(
                    child: InkWell(
                      borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                      onTap: () => Get.toNamed(AppRoutes.detectionConfig),
                      child: MetricCard(
                        label: 'DIP Mode',
                        value: AppFormatters.modeLabel(session.dipMode.value),
                        icon: Icons.auto_fix_high_rounded,
                        subtitle:
                            'conf >= ${session.confidence.value.toStringAsFixed(2)}',
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: AppSpacing.xl),
            Obx(() {
              final last = session.lastDetection.value;
              if (last == null) return const SizedBox.shrink();
              return Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const SectionHeader(title: 'Latest Session Result'),
                  Card(
                    child: ListTile(
                      leading: CircleAvatar(
                        backgroundColor: theme.colorScheme.primaryContainer,
                        child: Text(
                          '${last.result.totalChairs}',
                          style: TextStyle(
                            color: theme.colorScheme.primary,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      ),
                      title: Text(
                        '${last.result.totalChairs} chair${last.result.totalChairs == 1 ? '' : 's'} detected'
                        '${last.isPreview ? ' (Preview)' : ''}',
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                      subtitle: Text(
                        'Mean conf: ${AppFormatters.percent(last.result.confidenceStatistics.mean)} • ${AppFormatters.millis(last.timingsMs.total)}',
                      ),
                      trailing: const Icon(Icons.chevron_right_rounded),
                      onTap: () => Get.toNamed(AppRoutes.results),
                    ),
                  ),
                  const SizedBox(height: AppSpacing.xl),
                ],
              );
            }),
            const SectionHeader(title: 'Tools'),
            Card(
              child: Column(
                children: [
                  ListTile(
                    leading: const Icon(Icons.biotech_rounded),
                    title: const Text('DIP Analysis Lab'),
                    subtitle: const Text(
                      'Inspect CLAHE, gamma, filters, edges & histograms',
                    ),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: () => Get.toNamed(AppRoutes.dipAnalysis),
                  ),
                  const Divider(height: 1),
                  ListTile(
                    leading: const Icon(Icons.compare_rounded),
                    title: const Text('Original vs. Enhanced Comparison'),
                    subtitle: const Text(
                      'Evaluate preprocessing impact with a locked strategy',
                    ),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: () => Get.toNamed(AppRoutes.comparison),
                  ),
                  Obx(() {
                    if (!settings.previewModeEnabled.value) {
                      return const SizedBox.shrink();
                    }
                    return Column(
                      children: [
                        const Divider(height: 1),
                        ListTile(
                          leading: const Icon(Icons.science_rounded),
                          title: const Text('Open Preview Sample (Demo)'),
                          subtitle: const Text(
                            'Uses bundled Phase 5 fixture — not live detection',
                          ),
                          trailing: const Icon(Icons.chevron_right_rounded),
                          onTap: ScanActions.loadPreviewSample,
                        ),
                      ],
                    );
                  }),
                ],
              ),
            ),
            const SizedBox(height: AppSpacing.xl),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(AppSpacing.lg),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Icon(
                          Icons.info_outline_rounded,
                          size: 18,
                          color: theme.colorScheme.primary,
                        ),
                        const SizedBox(width: 8),
                        const Text(
                          'How ChairVision Works',
                          style: TextStyle(fontWeight: FontWeight.w700),
                        ),
                      ],
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'Photos are enhanced with OpenCV Digital Image Processing and analyzed remotely by YOLO11n. No account or database is required.',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: secondary,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
