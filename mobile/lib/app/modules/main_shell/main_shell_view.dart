import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/theme/app_spacing.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';
import '../dip_analysis/dip_analysis_view.dart';
import '../home/home_view.dart';
import '../home/scan_actions.dart';
import '../results/results_view.dart';
import '../settings/settings_view.dart';

class MainShellView extends StatefulWidget {
  const MainShellView({super.key});

  @override
  State<MainShellView> createState() => _MainShellViewState();
}

class _MainShellViewState extends State<MainShellView> {
  int _index = 0;

  @override
  Widget build(BuildContext context) {
    final pages = [
      HomeView(onNavigateTab: (i) => setState(() => _index = i)),
      const _ScanTabView(),
      const _AnalysisTabView(),
      const SettingsView(),
    ];

    return Scaffold(
      body: IndexedStack(index: _index, children: pages),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.home_outlined),
            selectedIcon: Icon(Icons.home_rounded),
            label: 'Home',
          ),
          NavigationDestination(
            icon: Icon(Icons.document_scanner_outlined),
            selectedIcon: Icon(Icons.document_scanner_rounded),
            label: 'Scan',
          ),
          NavigationDestination(
            icon: Icon(Icons.analytics_outlined),
            selectedIcon: Icon(Icons.analytics_rounded),
            label: 'Analysis',
          ),
          NavigationDestination(
            icon: Icon(Icons.settings_outlined),
            selectedIcon: Icon(Icons.settings_rounded),
            label: 'Settings',
          ),
        ],
      ),
    );
  }
}

class _ScanTabView extends StatelessWidget {
  const _ScanTabView();

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Scan Classroom')),
      body: Padding(
        padding: const EdgeInsets.all(AppSpacing.xxl),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(Icons.document_scanner_rounded, size: 72),
            const SizedBox(height: AppSpacing.lg),
            Text(
              'Choose how to capture',
              style: Theme.of(context).textTheme.headlineSmall
                  ?.copyWith(fontWeight: FontWeight.w800),
            ),
            const SizedBox(height: AppSpacing.sm),
            const Text(
              'Use your iPhone camera for live framing or pick an existing photograph from your gallery.',
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: AppSpacing.xxl),
            SizedBox(
              width: double.infinity,
              child: FilledButton.icon(
                onPressed: () => Get.toNamed(AppRoutes.camera),
                icon: const Icon(Icons.camera_alt_rounded),
                label: const Text('Open Camera'),
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: ScanActions.pickFromGallery,
                icon: const Icon(Icons.photo_library_rounded),
                label: const Text('Pick from Gallery'),
              ),
            ),
            const SizedBox(height: AppSpacing.md),
            TextButton.icon(
              onPressed: () => Get.toNamed(AppRoutes.detectionConfig),
              icon: const Icon(Icons.tune_rounded),
              label: const Text('Detection Settings'),
            ),
          ],
        ),
      ),
    );
  }
}

class _AnalysisTabView extends StatelessWidget {
  const _AnalysisTabView();

  @override
  Widget build(BuildContext context) {
    final session = Get.find<ScanSessionService>();
    return Obx(() {
      if (session.lastDetection.value != null) {
        return const ResultsView();
      }
      if (session.preparedImage.value != null) {
        return const DipAnalysisView();
      }
      return Scaffold(
        appBar: AppBar(title: const Text('Analysis')),
        body: EmptyStateView(
          icon: Icons.analytics_outlined,
          title: 'No Active Scan',
          message: 'Scan a classroom photo first to view detection results, comparisons, and Digital Image Processing analysis.',
          actionLabel: 'Open Camera',
          onAction: () => Get.toNamed(AppRoutes.camera),
        ),
      );
    });
  }
}
