import 'package:flutter/material.dart';
import 'package:get/get.dart';

import 'bindings/initial_binding.dart';
import 'core/config/app_config.dart';
import 'core/theme/app_theme.dart';
import 'data/services/chairvision_api_service.dart';
import 'data/services/settings_service.dart';
import 'routes/app_pages.dart';
import 'routes/app_routes.dart';

class ChairVisionApp extends StatelessWidget {
  const ChairVisionApp({
    super.key,
    required this.settingsService,
    this.apiServiceOverride,
    this.initialRoute = AppRoutes.splash,
  });

  final SettingsService settingsService;
  final ChairVisionApiService? apiServiceOverride;
  final String initialRoute;

  @override
  Widget build(BuildContext context) {
    return GetMaterialApp(
      title: AppConfig.appName,
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light,
      darkTheme: AppTheme.dark,
      themeMode: settingsService.themeMode.value,
      initialBinding: InitialBinding(
        settingsService: settingsService,
        apiServiceOverride: apiServiceOverride,
      ),
      initialRoute: initialRoute,
      getPages: AppPages.pages,
    );
  }
}
