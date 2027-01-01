import 'package:dio/dio.dart';

import '../config/api_config.dart';
import '../utils/validators.dart';
import 'api_error_mapper.dart';
import 'api_exception.dart';

class ApiClient {
  ApiClient({required String baseUrl, Dio? dio})
    : _dio =
          dio ??
          Dio(
            BaseOptions(
              baseUrl: AppValidators.normalizeBaseUrl(baseUrl),
              connectTimeout: ApiConfig.connectTimeout,
              sendTimeout: ApiConfig.sendTimeout,
              receiveTimeout: ApiConfig.receiveTimeout,
              headers: const {'Accept': 'application/json'},
            ),
          );

  final Dio _dio;

  String get baseUrl => _dio.options.baseUrl;

  void updateBaseUrl(String newBaseUrl) {
    _dio.options.baseUrl = AppValidators.normalizeBaseUrl(newBaseUrl);
  }

  Future<Map<String, dynamic>> getJson(
    String path, {
    Duration? timeout,
    CancelToken? cancelToken,
  }) async {
    try {
      final response = await _dio.get<dynamic>(
        path,
        cancelToken: cancelToken,
        options: timeout != null
            ? Options(sendTimeout: timeout, receiveTimeout: timeout)
            : null,
      );
      if (response.data is Map<String, dynamic>) {
        return response.data as Map<String, dynamic>;
      }
      throw const ApiException(
        code: 'INVALID_RESPONSE',
        message: 'Backend returned an unexpected non-JSON response.',
      );
    } on DioException catch (e) {
      throw ApiErrorMapper.fromDioError(e);
    }
  }

  Future<Map<String, dynamic>> postMultipart(
    String path, {
    required FormData formData,
    ProgressCallback? onSendProgress,
    CancelToken? cancelToken,
  }) async {
    try {
      final response = await _dio.post<dynamic>(
        path,
        data: formData,
        onSendProgress: onSendProgress,
        cancelToken: cancelToken,
        options: Options(contentType: 'multipart/form-data'),
      );
      if (response.data is Map<String, dynamic>) {
        return response.data as Map<String, dynamic>;
      }
      throw const ApiException(
        code: 'INVALID_RESPONSE',
        message: 'Backend returned an unexpected response payload.',
      );
    } on DioException catch (e) {
      throw ApiErrorMapper.fromDioError(e);
    }
  }
}
