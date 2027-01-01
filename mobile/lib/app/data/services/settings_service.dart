import 'package:flutter/material.dart';
import 'package:get/get.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../../core/config/api_config.dart';
import '../../core/config/app_config.dart';
import '../../core/utils/validators.dart';

/// Lightweight local preferences persistence (NOT a database or scan history).
class SettingsService extends GetxService {
  static const _kBackendUrl = 'cv_backend_url';
  static const _kThemeMode = 'cv_theme_mode';
  static const _kProfile = 'cv_profile';
  static const _kDipMode = 'cv_dip_mode';
  static const _kConfidence = 'cv_confidence';
  static const _kIou = 'cv_iou';
  static const _kIncludeEnhanced = 'cv_include_enhanced';
  static const _kIncludeDiagnostics = 'cv_include_diagnostics';
  static const _kOutputFormat = 'cv_output_format';
  static const _kPreviewMode = 'cv_preview_mode';

  SharedPreferences? _prefs;

  final backendUrl = AppConfig.buildTimeApiBaseUrl.obs;
  final themeMode = ThemeMode.system.obs;
  final defaultProfile = ApiConfig.defaultProfile.obs;
  final defaultDipMode = ApiConfig.defaultDipMode.obs;
  final defaultConfidence = ApiConfig.defaultConfidence.obs;
  final defaultIou = ApiConfig.defaultIou.obs;
  final includeEnhancedImage = false.obs;
  final includeDiagnostics = false.obs;
  final outputFormat = ApiConfig.defaultOutputFormat.obs;
  final previewModeEnabled = AppConfig.buildTimePreviewMode.obs;

  Future<SettingsService> init({SharedPreferences? prefsOverride}) async {
    _prefs = prefsOverride ?? await SharedPreferences.getInstance();
    final savedUrl = _prefs?.getString(_kBackendUrl);
    if (savedUrl != null &&
        AppValidators.validateBackendUrl(savedUrl) == null) {
      backendUrl.value = AppValidators.normalizeBaseUrl(savedUrl);
    }
    final savedTheme = _prefs?.getString(_kThemeMode);
    themeMode.value = switch (savedTheme) {
      'light' => ThemeMode.light,
      'dark' => ThemeMode.dark,
      _ => ThemeMode.system,
    };
    defaultProfile.value =
        _prefs?.getString(_kProfile) ?? ApiConfig.defaultProfile;
    defaultDipMode.value =
        _prefs?.getString(_kDipMode) ?? ApiConfig.defaultDipMode;
    defaultConfidence.value =
        _prefs?.getDouble(_kConfidence) ?? ApiConfig.defaultConfidence;
    defaultIou.value = _prefs?.getDouble(_kIou) ?? ApiConfig.defaultIou;
    includeEnhancedImage.value = _prefs?.getBool(_kIncludeEnhanced) ?? false;
    includeDiagnostics.value = _prefs?.getBool(_kIncludeDiagnostics) ?? false;
    outputFormat.value =
        _prefs?.getString(_kOutputFormat) ?? ApiConfig.defaultOutputFormat;
    previewModeEnabled.value =
        _prefs?.getBool(_kPreviewMode) ?? AppConfig.buildTimePreviewMode;
    return this;
  }

  Future<void> setBackendUrl(String url) async {
    final normalized = AppValidators.normalizeBaseUrl(url);
    backendUrl.value = normalized;
    await _prefs?.setString(_kBackendUrl, normalized);
  }

  Future<void> resetBackendUrl() async {
    backendUrl.value = AppConfig.buildTimeApiBaseUrl;
    await _prefs?.remove(_kBackendUrl);
  }

  Future<void> setThemeMode(ThemeMode mode) async {
    themeMode.value = mode;
    Get.changeThemeMode(mode);
    final raw = switch (mode) {
      ThemeMode.light => 'light',
      ThemeMode.dark => 'dark',
      ThemeMode.system => 'system',
    };
    await _prefs?.setString(_kThemeMode, raw);
  }

  Future<void> setDetectionPreferences({
    required String profile,
    required String dipMode,
    required double confidence,
    required double iou,
    required bool includeEnhanced,
    required bool includeDiag,
    required String format,
  }) async {
    defaultProfile.value = profile;
    defaultDipMode.value = dipMode;
    defaultConfidence.value = confidence;
    defaultIou.value = iou;
    includeEnhancedImage.value = includeEnhanced;
    includeDiagnostics.value = includeDiag;
    outputFormat.value = format;

    await _prefs?.setString(_kProfile, profile);
    await _prefs?.setString(_kDipMode, dipMode);
    await _prefs?.setDouble(_kConfidence, confidence);
    await _prefs?.setDouble(_kIou, iou);
    await _prefs?.setBool(_kIncludeEnhanced, includeEnhanced);
    await _prefs?.setBool(_kIncludeDiagnostics, includeDiag);
    await _prefs?.setString(_kOutputFormat, format);
  }

  Future<void> setPreviewMode(bool enabled) async {
    previewModeEnabled.value = enabled;
    await _prefs?.setBool(_kPreviewMode, enabled);
  }

  Future<void> resetAllDefaults() async {
    await setDetectionPreferences(
      profile: ApiConfig.defaultProfile,
      dipMode: ApiConfig.defaultDipMode,
      confidence: ApiConfig.defaultConfidence,
      iou: ApiConfig.defaultIou,
      includeEnhanced: false,
      includeDiag: false,
      format: ApiConfig.defaultOutputFormat,
    );
    await setThemeMode(ThemeMode.system);
    await resetBackendUrl();
    await setPreviewMode(AppConfig.buildTimePreviewMode);
  }
}
