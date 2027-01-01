import 'package:dio/dio.dart';

import 'api_exception.dart';

class ApiErrorMapper {
  const ApiErrorMapper._();

  static ApiException fromDioError(DioException error) {
    if (error.type == DioExceptionType.cancel) {
      return const ApiException(
        code: 'REQUEST_CANCELLED',
        message:
            'Upload cancelled. Note: server processing may finish briefly.',
      );
    }

    if (error.type == DioExceptionType.connectionTimeout ||
        error.type == DioExceptionType.sendTimeout ||
        error.type == DioExceptionType.receiveTimeout) {
      return const ApiException(
        code: 'TIMEOUT',
        message: 'The request timed out. Check your connection or try a faster detection profile.',
      );
    }

    final response = error.response;
    if (response != null) {
      final status = response.statusCode;
      final retryHeader = response.headers.value('retry-after');
      final retrySeconds = retryHeader != null
          ? int.tryParse(retryHeader)
          : null;
      final data = response.data;
      if (data is Map<String, dynamic>) {
        final err = data['error'];
        if (err is Map<String, dynamic>) {
          final code = (err['code'] as String?) ?? 'HTTP_ERROR';
          final serverMsg =
              (err['message'] as String?) ?? _defaultMessageForCode(code);
          return ApiException(
            code: code,
            message: serverMsg,
            statusCode: status,
            requestId: data['request_id'] as String?,
            retryAfterSeconds: retrySeconds,
          );
        }
      }
      return ApiException(
        code: 'HTTP_$status',
        message: _defaultMessageForStatus(status),
        statusCode: status,
        retryAfterSeconds: retrySeconds,
      );
    }

    return const ApiException(
      code: 'CONNECTION_FAILED',
      message: 'Unable to reach the ChairVision backend. Verify the server URL and Wi-Fi connection.',
    );
  }

  static String _defaultMessageForCode(String code) => switch (code) {
    'EMPTY_FILE' => 'The selected image file is empty.',
    'FILE_TOO_LARGE' => 'The image exceeds the 15 MB upload limit.',
    'UNSUPPORTED_IMAGE_FORMAT' =>
      'Unsupported image format. Convert to JPEG, PNG, or WEBP.',
    'INVALID_IMAGE' => 'The selected file is not a valid or readable image.',
    'IMAGE_TOO_LARGE' => 'Image resolution exceeds the 25 MP backend limit.',
    'INVALID_CONFIGURATION' => 'One or more detection settings are invalid.',
    'MODEL_NOT_READY' =>
      'The detection model is still starting up. Try again shortly.',
    'SERVER_BUSY' => 'The backend is currently busy processing another scan.',
    'RATE_LIMIT_EXCEEDED' =>
      'Too many requests. Please wait a moment and retry.',
    'RESPONSE_TOO_LARGE' => 'Response image exceeded the size budget. Try disabling extra outputs or lower quality.',
    _ => 'An unexpected backend error occurred.',
  };

  static String _defaultMessageForStatus(int? status) => switch (status) {
    400 => 'Invalid request or image payload.',
    413 => 'The uploaded image or response is too large.',
    415 => 'Unsupported image format. Use JPEG, PNG, or WEBP.',
    422 => 'Invalid detection parameters.',
    429 => 'Rate limit exceeded. Please wait and retry.',
    503 => 'Backend service is temporarily unavailable or busy.',
    _ => 'Server error ($status). Please try again.',
  };
}
