import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/config/app_config.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../core/utils/validators.dart';
import '../../data/services/chairvision_api_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../data/services/settings_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';
import '../home/scan_actions.dart';

class SettingsView extends StatelessWidget {
  const SettingsView({super.key});

  Future<void> _editBackendUrl(BuildContext context) async {
    final settings = Get.find<SettingsService>();
    final api = Get.find<ChairVisionApiService>();
    final ctrl = TextEditingController(text: settings.backendUrl.value);
    String? error;

    await Get.dialog(
      StatefulBuilder(
        builder: (context, setState) => AlertDialog(
          title: const Text('Backend Server URL'),
          content: TextField(
            controller: ctrl,
            keyboardType: TextInputType.url,
            decoration: InputDecoration(
              labelText: 'Base URL',
              hintText: 'http://192.168.100.224:8000',
              errorText: error,
            ),
          ),
          actions: [
            TextButton(onPressed: Get.back, child: const Text('Cancel')),
            FilledButton(
              onPressed: () async {
                final err = AppValidators.validateBackendUrl(ctrl.text);
                if (err != null) {
                  setState(() => error = err);
                  return;
                }
                await settings.setBackendUrl(ctrl.text);
                api.updateBaseUrl(settings.backendUrl.value);
                Get.back();
                await ScanActions.checkBackendConnectivity();
              },
              child: const Text('Save'),
            ),
          ],
        ),
      ),
    );
    ctrl.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final settings = Get.find<SettingsService>();
    final session = Get.find<ScanSessionService>();
    final api = Get.find<ChairVisionApiService>();

    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(
        padding: const EdgeInsets.all(AppSpacing.lg),
        children: [
          const SectionHeader(title: 'Appearance'),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(AppSpacing.md),
              child: Obx(
                () => SegmentedButton<ThemeMode>(
                  segments: const [
                    ButtonSegment(
                      value: ThemeMode.system,
                      label: Text('System'),
                    ),
                    ButtonSegment(value: ThemeMode.light, label: Text('Light')),
                    ButtonSegment(value: ThemeMode.dark, label: Text('Dark')),
                  ],
                  selected: {settings.themeMode.value},
                  onSelectionChanged: (s) => settings.setThemeMode(s.first),
                ),
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'Detection Preferences'),
          Card(
            child: Obx(
              () => ListTile(
                leading: const Icon(Icons.tune_rounded),
                title: const Text('Default Profile & DIP Mode'),
                subtitle: Text(
                  '${AppFormatters.profileLabel(settings.defaultProfile.value)} • ${AppFormatters.modeLabel(settings.defaultDipMode.value)} • conf ${settings.defaultConfidence.value.toStringAsFixed(2)}',
                ),
                trailing: const Icon(Icons.chevron_right_rounded),
                onTap: () => Get.toNamed(AppRoutes.detectionConfig),
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'Backend Server'),
          Card(
            child: Obx(
              () => Column(
                children: [
                  ListTile(
                    leading: const Icon(Icons.dns_rounded),
                    title: const Text('API Base URL'),
                    subtitle: Text(settings.backendUrl.value),
                    trailing: const Icon(Icons.edit_rounded, size: 18),
                    onTap: () => _editBackendUrl(context),
                  ),
                  const Divider(height: 1),
                  Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 16,
                      vertical: 10,
                    ),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        BackendStatusBadge(
                          state: session.connectionState.value,
                          device: session.health.value?.model.device,
                        ),
                        TextButton(
                          onPressed: ScanActions.checkBackendConnectivity,
                          child: const Text('Test'),
                        ),
                      ],
                    ),
                  ),
                  const Divider(height: 1),
                  ListTile(
                    leading: const Icon(Icons.restore_rounded),
                    title: const Text('Reset URL to Build Default'),
                    subtitle: Text(AppConfig.buildTimeApiBaseUrl),
                    onTap: () async {
                      await settings.resetBackendUrl();
                      api.updateBaseUrl(settings.backendUrl.value);
                      await ScanActions.checkBackendConnectivity();
                    },
                  ),
                  const Divider(height: 1),
                  SwitchListTile(
                    title: const Text('Development Preview Mode'),
                    subtitle: const Text(
                      'Allows opening bundled fixture without backend',
                    ),
                    value: settings.previewModeEnabled.value,
                    onChanged: settings.setPreviewMode,
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: AppSpacing.lg),
          const SectionHeader(title: 'Application'),
          Card(
            child: Column(
              children: [
                ListTile(
                  leading: const Icon(Icons.info_outline_rounded),
                  title: const Text('About & Privacy'),
                  subtitle: Text(
                    '${AppConfig.appName} v${AppConfig.appVersion}',
                  ),
                  trailing: const Icon(Icons.chevron_right_rounded),
                  onTap: () => Get.toNamed(AppRoutes.about),
                ),
                const Divider(height: 1),
                ListTile(
                  leading: const Icon(Icons.restart_alt_rounded),
                  title: const Text('Reset All Preferences'),
                  onTap: () async {
                    await settings.resetAllDefaults();
                    session.syncFromSettings(settings);
                    api.updateBaseUrl(settings.backendUrl.value);
                    Get.snackbar('Reset', 'Preferences restored to defaults.');
                  },
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
