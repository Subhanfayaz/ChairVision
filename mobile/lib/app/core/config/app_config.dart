class AppConfig {
  const AppConfig._();

  static const String appName = 'ChairVision';
  static const String tagline = 'See. Detect. Count.';
  static const String appVersion = '1.0.0';

  /// Build-time backend URL override:
  ///   flutter run --dart-define=API_BASE_URL=http://192.168.100.224:8000
  /// For production Railway deployment:
  ///   `flutter build ipa --dart-define=API_BASE_URL=https://<domain>.up.railway.app`
  ///
  /// Deliberately empty by default rather than hardcoded localhost so physical
  /// iPhones prompt/use the configured LAN or Railway URL clearly.
  static const String buildTimeApiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'http://192.168.100.224:8000',
  );

  /// Explicitly opt-in development Preview Mode (disabled by default).
  static const bool buildTimePreviewMode = bool.fromEnvironment(
    'ENABLE_PREVIEW_MODE',
    defaultValue: false,
  );
}
