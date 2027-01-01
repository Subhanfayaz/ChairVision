class ApiEndpoints {
  const ApiEndpoints._();

  static const String root = '/';
  static const String health = '/health';
  static const String healthLive = '/health/live';
  static const String healthReady = '/health/ready';
  static const String capabilities = '/api/v1/capabilities';
  static const String detect = '/api/v1/detect';
  static const String compare = '/api/v1/compare';
  static const String preprocess = '/api/v1/preprocess';
}

class ApiConfig {
  const ApiConfig._();

  static const Duration connectTimeout = Duration(seconds: 15);
  static const Duration sendTimeout = Duration(seconds: 90);
  static const Duration receiveTimeout = Duration(seconds: 120);
  static const Duration healthTimeout = Duration(seconds: 6);

  static const int maxUploadBytes = 15 * 1024 * 1024; // 15 MB
  static const int maxImagePixels = 25000000; // 25 MP
  static const String defaultProfile = 'auto';
  static const String defaultDipMode = 'adaptive';
  static const double defaultConfidence = 0.25;
  static const double defaultIou = 0.45;
  static const String defaultOutputFormat = 'jpeg';
  static const int defaultOutputQuality = 85;
}
