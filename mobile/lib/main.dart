import 'package:flutter/material.dart';

import 'app/app.dart';
import 'app/data/services/settings_service.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final settings = await SettingsService().init();
  runApp(ChairVisionApp(settingsService: settings));
}
