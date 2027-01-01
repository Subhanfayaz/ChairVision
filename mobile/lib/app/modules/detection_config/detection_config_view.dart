import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/config/api_config.dart';
import '../../core/theme/app_colors.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/services/scan_session_service.dart';
import '../../data/services/settings_service.dart';
import '../../shared/widgets/common_widgets.dart';

class DetectionConfigView extends StatefulWidget {
  const DetectionConfigView({super.key});

  @override
  State<DetectionConfigView> createState() => _DetectionConfigViewState();
}

class _DetectionConfigViewState extends State<DetectionConfigView> {
  final _session = Get.find<ScanSessionService>();
  final _settings = Get.find<SettingsService>();

  late String _profile = _session.profile.value;
  late String _dipMode = _session.dipMode.value;
  late double _confidence = _session.confidence.value;
  late double _iou = _session.iou.value;
  late bool _includeEnhanced = _session.includeEnhanced.value;
  late bool _includeDiag = _session.includeDiagnostics.value;
  late String _outputFormat = _session.outputFormat.value;

  static const _profiles = [
    (
      'auto',
      'Auto',
      'Automatically selects the best strategy using bounded escalation.',
      Icons.auto_awesome_rounded,
    ),
    (
      'fast',
      'Fast',
      'Quick global detection (640 px) for simpler classrooms.',
      Icons.bolt_rounded,
    ),
    (
      'balanced',
      'Balanced',
      'Good speed and detail using global 960 px inference.',
      Icons.balance_rounded,
    ),
    (
      'high_accuracy',
      'High Accuracy',
      'Detailed fused global + tiled inference for dense scenes (does not guarantee higher accuracy).',
      Icons.grid_view_rounded,
    ),
  ];

  static const _modes = ['adaptive', 'balanced', 'low_light', 'original'];

  Future<void> _save() async {
    _session.profile.value = _profile;
    _session.dipMode.value = _dipMode;
    _session.confidence.value = _confidence;
    _session.iou.value = _iou;
    _session.includeEnhanced.value = _includeEnhanced;
    _session.includeDiagnostics.value = _includeDiag;
    _session.outputFormat.value = _outputFormat;

    await _settings.setDetectionPreferences(
      profile: _profile,
      dipMode: _dipMode,
      confidence: _confidence,
      iou: _iou,
      includeEnhanced: _includeEnhanced,
      includeDiag: _includeDiag,
      format: _outputFormat,
    );
    Get.back();
  }

  void _resetDefaults() {
    setState(() {
      _profile = ApiConfig.defaultProfile;
      _dipMode = ApiConfig.defaultDipMode;
      _confidence = ApiConfig.defaultConfidence;
      _iou = ApiConfig.defaultIou;
      _includeEnhanced = false;
      _includeDiag = false;
      _outputFormat = ApiConfig.defaultOutputFormat;
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final caps = _session.capabilities.value;
    final confMin = caps?.confidenceRange.min ?? 0.10;
    final confMax = caps?.confidenceRange.max ?? 0.90;
    final iouMin = caps?.iouRange.min ?? 0.10;
    final iouMax = caps?.iouRange.max ?? 0.90;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Detection Settings'),
        actions: [
          TextButton(onPressed: _resetDefaults, child: const Text('Reset')),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          const SectionHeader(title: 'Detection Profile'),
          for (final (id, title, desc, icon) in _profiles) ...[
            Card(
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                side: BorderSide(
                  color: _profile == id
                      ? theme.colorScheme.primary
                      : theme.dividerColor,
                  width: _profile == id ? 2 : 1,
                ),
              ),
              child: InkWell(
                borderRadius: BorderRadius.circular(AppSpacing.radiusLg),
                onTap: () => setState(() => _profile = id),
                child: Padding(
                  padding: const EdgeInsets.all(AppSpacing.md),
                  child: Row(
                    children: [
                      Container(
                        padding: const EdgeInsets.all(10),
                        decoration: BoxDecoration(
                          color: _profile == id
                              ? theme.colorScheme.primaryContainer
                              : theme.colorScheme.surfaceContainerHighest,
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Icon(
                          icon,
                          color: _profile == id
                              ? theme.colorScheme.primary
                              : null,
                        ),
                      ),
                      const SizedBox(width: AppSpacing.md),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              title,
                              style: const TextStyle(
                                fontWeight: FontWeight.w700,
                                fontSize: 15,
                              ),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              desc,
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.brightness == Brightness.dark
                                    ? AppColors.darkSecondaryText
                                    : AppColors.lightSecondaryText,
                              ),
                            ),
                          ],
                        ),
                      ),
                      Icon(
                        _profile == id
                            ? Icons.radio_button_checked_rounded
                            : Icons.radio_button_off_rounded,
                        color: _profile == id
                            ? theme.colorScheme.primary
                            : null,
                      ),
                    ],
                  ),
                ),
              ),
            ),
            const SizedBox(height: AppSpacing.sm),
          ],
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'DIP Preprocessing Mode'),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: _modes.map((m) {
              return ChoiceChip(
                label: Text(AppFormatters.modeLabel(m)),
                selected: _dipMode == m,
                onSelected: (_) => setState(() => _dipMode = m),
              );
            }).toList(),
          ),
          const SizedBox(height: AppSpacing.lg),
          Card(
            child: ExpansionTile(
              title: const Text(
                'Advanced Settings',
                style: TextStyle(fontWeight: FontWeight.w600),
              ),
              childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text('Confidence threshold'),
                    Text(
                      _confidence.toStringAsFixed(2),
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ],
                ),
                Slider(
                  value: _confidence.clamp(confMin, confMax),
                  min: confMin,
                  max: confMax,
                  divisions: ((confMax - confMin) * 20).round(),
                  onChanged: (v) => setState(() => _confidence = v),
                ),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text('NMS IoU threshold'),
                    Text(
                      _iou.toStringAsFixed(2),
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ],
                ),
                Slider(
                  value: _iou.clamp(iouMin, iouMax),
                  min: iouMin,
                  max: iouMax,
                  divisions: ((iouMax - iouMin) * 20).round(),
                  onChanged: (v) => setState(() => _iou = v),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Include enhanced image'),
                  value: _includeEnhanced,
                  onChanged: (v) => setState(() => _includeEnhanced = v),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Include diagnostic tile overlays'),
                  subtitle: const Text('Larger response payload when tiled'),
                  value: _includeDiag,
                  onChanged: (v) => setState(() => _includeDiag = v),
                ),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Text('Output format'),
                    SegmentedButton<String>(
                      segments: const [
                        ButtonSegment(value: 'jpeg', label: Text('JPEG')),
                        ButtonSegment(value: 'png', label: Text('PNG')),
                      ],
                      selected: {_outputFormat},
                      onSelectionChanged: (s) =>
                          setState(() => _outputFormat = s.first),
                    ),
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(height: AppSpacing.xl),
          SizedBox(
            width: double.infinity,
            child: FilledButton(
              onPressed: _save,
              child: const Text('Save Settings'),
            ),
          ),
        ],
      ),
    );
  }
}
