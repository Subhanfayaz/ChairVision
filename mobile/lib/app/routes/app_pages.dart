import 'package:get/get.dart';

import '../modules/about/about_view.dart';
import '../modules/camera/camera_view.dart';
import '../modules/comparison/comparison_view.dart';
import '../modules/detection_config/detection_config_view.dart';
import '../modules/detection_details/detection_details_view.dart';
import '../modules/dip_analysis/dip_analysis_view.dart';
import '../modules/image_preview/image_preview_view.dart';
import '../modules/image_viewer/image_viewer_view.dart';
import '../modules/main_shell/main_shell_view.dart';
import '../modules/processing/processing_view.dart';
import '../modules/results/results_view.dart';
import '../modules/splash/splash_view.dart';
import 'app_routes.dart';

class AppPages {
  const AppPages._();

  static final List<GetPage<dynamic>> pages = [
    GetPage(name: AppRoutes.splash, page: () => const SplashView()),
    GetPage(name: AppRoutes.main, page: () => const MainShellView()),
    GetPage(name: AppRoutes.camera, page: () => const CameraView()),
    GetPage(name: AppRoutes.imagePreview, page: () => const ImagePreviewView()),
    GetPage(
      name: AppRoutes.detectionConfig,
      page: () => const DetectionConfigView(),
    ),
    GetPage(name: AppRoutes.processing, page: () => const ProcessingView()),
    GetPage(name: AppRoutes.results, page: () => const ResultsView()),
    GetPage(
      name: AppRoutes.detectionDetails,
      page: () => const DetectionDetailsView(),
    ),
    GetPage(name: AppRoutes.comparison, page: () => const ComparisonView()),
    GetPage(name: AppRoutes.dipAnalysis, page: () => const DipAnalysisView()),
    GetPage(name: AppRoutes.imageViewer, page: () => const ImageViewerView()),
    GetPage(name: AppRoutes.about, page: () => const AboutView()),
  ];
}
