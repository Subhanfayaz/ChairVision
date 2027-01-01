import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/network/api_exception.dart';
import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/services/chairvision_api_service.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';

class ProcessingView extends StatefulWidget {
  const ProcessingView({super.key});

  @override
  State<ProcessingView> createState() => _ProcessingViewState();
}

class _ProcessingViewState extends State<ProcessingView> {
  final _session = Get.find<ScanSessionService>();
  final _api = Get.find<ChairVisionApiService>();
  CancelToken? _cancelToken;

  bool _isSubmitting = false;
  double _uploadProgress = 0.0;
  bool _uploadFinished = false;
  String _statusLabel = 'Preparing photograph...';
  ApiException? _error;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _startDetection());
  }

  @override
  void dispose() {
    _cancelToken?.cancel();
    super.dispose();
  }

  Future<void> _startDetection() async {
    if (_isSubmitting) return;
    final prep = _session.preparedImage.value;
    if (prep == null) {
      Get.offNamed(AppRoutes.main);
      return;
    }

    _cancelToken = CancelToken();
    setState(() {
      _isSubmitting = true;
      _error = null;
      _uploadProgress = 0.0;
      _uploadFinished = false;
      _statusLabel = 'Uploading photograph...';
    });

    try {
      final response = await _api.detectChairs(
        filePath: prep.filePath,
        profile: _session.profile.value,
        mode: _session.dipMode.value,
        confidence: _session.confidence.value,
        iou: _session.iou.value,
        includeAnnotatedImage: true,
        includeEnhancedImage: _session.includeEnhanced.value,
        includeDiagnostics: _session.includeDiagnostics.value,
        outputFormat: _session.outputFormat.value,
        cancelToken: _cancelToken,
        onSendProgress: (sent, total) {
          if (!mounted || total <= 0) return;
          final pct = (sent / total).clamp(0.0, 1.0);
          setState(() {
            _uploadProgress = pct;
            if (pct >= 1.0 && !_uploadFinished) {
              _uploadFinished = true;
              _statusLabel = 'Analyzing classroom...';
            }
          });
        },
      );
      if (!mounted) return;
      setState(() => _statusLabel = 'Preparing results...');
      _session.setDetectionResult(response);
      Get.offNamed(AppRoutes.results);
    } on ApiException catch (e) {
      if (!mounted) return;
      if (e.isCancelled) {
        Get.back();
        Get.snackbar(
          'Scan Cancelled',
          e.message,
          snackPosition: SnackPosition.BOTTOM,
        );
        return;
      }
      setState(() {
        _error = e;
        _isSubmitting = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = ApiException(code: 'UNEXPECTED', message: e.toString());
        _isSubmitting = false;
      });
    }
  }

  void _cancel() {
    _cancelToken?.cancel('Cancelled by user');
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bytes = _session.selectedImageBytes.value;

    return PopScope(
      canPop: _error != null,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('Analyzing'),
          automaticallyImplyLeading: _error != null,
        ),
        body: SafeArea(
          child: _error != null
              ? ErrorStateView(
                  title: 'Detection Failed',
                  message: _error!.message,
                  onRetry: _startDetection,
                  secondaryLabel: 'Back to Preview',
                  onSecondary: Get.back,
                )
              : Padding(
                  padding: const EdgeInsets.all(AppSpacing.xxl),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      if (bytes != null)
                        ClipRRect(
                          borderRadius: BorderRadius.circular(
                            AppSpacing.radiusLg,
                          ),
                          child: SizedBox(
                            height: 220,
                            width: double.infinity,
                            child: Stack(
                              fit: StackFit.expand,
                              children: [
                                Image.memory(bytes, fit: BoxFit.cover),
                                Container(
                                  color: Colors.black.withValues(alpha: 0.30),
                                  child: const Center(
                                    child: CircularProgressIndicator(
                                      color: Colors.white,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      const SizedBox(height: AppSpacing.xxl),
                      Text(
                        _statusLabel,
                        style: theme.textTheme.titleLarge?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      Text(
                        'Profile: ${AppFormatters.profileLabel(_session.profile.value)} • DIP: ${AppFormatters.modeLabel(_session.dipMode.value)}',
                        style: theme.textTheme.bodyMedium,
                      ),
                      const SizedBox(height: AppSpacing.xl),
                      LinearProgressIndicator(
                        value: _uploadFinished ? null : _uploadProgress,
                        minHeight: 8,
                        borderRadius: BorderRadius.circular(999),
                      ),
                      const SizedBox(height: AppSpacing.sm),
                      Text(
                        _uploadFinished
                            ? 'Waiting for backend inference...'
                            : 'Uploading ${(100 * _uploadProgress).round()}%',
                        style: theme.textTheme.bodySmall,
                      ),
                      const SizedBox(height: AppSpacing.xxxl),
                      OutlinedButton.icon(
                        onPressed: _cancel,
                        icon: const Icon(Icons.close_rounded),
                        label: const Text('Cancel Scan'),
                      ),
                    ],
                  ),
                ),
        ),
      ),
    );
  }
}
