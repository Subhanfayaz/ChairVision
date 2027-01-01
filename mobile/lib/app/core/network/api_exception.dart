class ApiException implements Exception {
  const ApiException({
    required this.code,
    required this.message,
    this.statusCode,
    this.requestId,
    this.retryAfterSeconds,
  });

  final String code;
  final String message;
  final int? statusCode;
  final String? requestId;
  final int? retryAfterSeconds;

  bool get isCancelled => code == 'REQUEST_CANCELLED';
  bool get isNetworkError =>
      code == 'NO_CONNECTION' ||
      code == 'TIMEOUT' ||
      code == 'CONNECTION_FAILED';

  @override
  String toString() => 'ApiException($code, status=$statusCode): $message';
}
