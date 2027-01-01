import 'package:get/get.dart';

import '../core/network/api_client.dart';
import '../data/services/chairvision_api_service.dart';
import '../data/services/image_preparation_service.dart';
import '../data/services/preview_data_service.dart';
import '../data/services/result_export_service.dart';
import '../data/services/scan_session_service.dart';
import '../data/services/settings_service.dart';

class InitialBinding extends Bindings {
  InitialBinding({required this.settingsService, this.apiServiceOverride});

  final SettingsService settingsService;
  final ChairVisionApiService? apiServiceOverride;

  @override
  void dependencies() {
    if (!Get.isRegistered<SettingsService>()) {
      Get.put<SettingsService>(settingsService, permanent: true);
    }
    if (!Get.isRegistered<ScanSessionService>()) {
      final session = ScanSessionService()..syncFromSettings(settingsService);
      Get.put<ScanSessionService>(session, permanent: true);
    }
    if (!Get.isRegistered<ChairVisionApiService>()) {
      final svc =
          apiServiceOverride ??
          ChairVisionApiService(
            ApiClient(baseUrl: settingsService.backendUrl.value),
          );
      Get.put<ChairVisionApiService>(svc, permanent: true);
    }
    if (!Get.isRegistered<ImagePreparationService>()) {
      Get.put<ImagePreparationService>(
        ImagePreparationService(),
        permanent: true,
      );
    }
    if (!Get.isRegistered<ResultExportService>()) {
      Get.put<ResultExportService>(ResultExportService(), permanent: true);
    }
    if (!Get.isRegistered<PreviewDataService>()) {
      Get.put<PreviewDataService>(PreviewDataService(), permanent: true);
    }
  }
}
