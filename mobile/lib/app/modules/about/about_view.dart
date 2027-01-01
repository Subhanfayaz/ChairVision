import 'package:flutter/material.dart';

import '../../core/config/app_config.dart';
import '../../core/theme/app_spacing.dart';
import '../../shared/widgets/chairvision_logo.dart';
import '../../shared/widgets/common_widgets.dart';

class AboutView extends StatelessWidget {
  const AboutView({super.key});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('About & Privacy')),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          Center(
            child: Column(
              children: [
                const ChairVisionLogo(size: 72),
                const SizedBox(height: AppSpacing.md),
                Text(
                  AppConfig.appName,
                  style: theme.textTheme.headlineSmall?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
                ),
                Text(
                  AppConfig.tagline,
                  style: TextStyle(color: theme.colorScheme.primary),
                ),
                const SizedBox(height: 4),
                Text(
                  'Version ${AppConfig.appVersion}',
                  style: theme.textTheme.bodySmall,
                ),
              ],
            ),
          ),
          const SizedBox(height: AppSpacing.xl),
          const SectionHeader(title: 'System Architecture'),
          const Card(
            child: Padding(
              padding: EdgeInsets.all(AppSpacing.lg),
              child: Text(
                'ChairVision is a university Digital Image Processing project combining traditional OpenCV preprocessing (CLAHE in LAB color space, adaptive gamma, Gaussian/bilateral filtering, unsharp masking, Canny & morphological edge analysis) with pretrained Ultralytics YOLO11n detection (COCO class 56: chair), overlapping tiled inference, and a Flutter + GetX mobile interface connected to a FastAPI backend.',
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'Known Limitations'),
          const Card(
            child: Padding(
              padding: EdgeInsets.all(AppSpacing.lg),
              child: Text(
                '• Detects supported visible chair appearances only (no material/subtype classification).\n'
                '• Heavily occluded or completely hidden chairs cannot be counted from a single 2D photo.\n'
                '• Unusual seating (e.g., tightly stacked chairs or rear-view auditorium tiers) may be missed.\n'
                '• Detection confidence is NOT verified accuracy; manual verification may be needed.\n'
                '• DIP image enhancement does not guarantee higher detection accuracy on every scene.',
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'Privacy'),
          const Card(
            child: Padding(
              padding: EdgeInsets.all(AppSpacing.lg),
              child: Text(
                '• Photographs are uploaded to your configured backend URL for processing (not purely on-device).\n'
                '• No account, login, Firebase, or database is used.\n'
                '• The backend is stateless and designed not to retain photographs permanently.\n'
                '• Temporary files may be created locally during format conversion or sharing and cleaned afterward.\n'
                '• Production deployments must use HTTPS encryption.',
              ),
            ),
          ),
        ],
      ),
    );
  }
}
