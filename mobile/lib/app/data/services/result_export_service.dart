import 'dart:io';
import 'dart:typed_data';

import 'package:gal/gal.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import '../../core/utils/formatters.dart';
import '../models/detection_models.dart';

class ResultExportService {
  Future<void> saveImageBytesToGallery(Uint8List bytes, {String? name}) async {
    final hasAccess = await Gal.hasAccess(toAlbum: false);
    if (!hasAccess) {
      final granted = await Gal.requestAccess(toAlbum: false);
      if (!granted) {
        throw Exception('Photo library permission denied.');
      }
    }
    final tempDir = await getTemporaryDirectory();
    final filename =
        name ?? 'chairvision_${DateTime.now().millisecondsSinceEpoch}.jpg';
    final file = File(p.join(tempDir.path, filename));
    await file.writeAsBytes(bytes, flush: true);
    try {
      await Gal.putImage(file.path);
    } finally {
      try {
        if (await file.exists()) await file.delete();
      } catch (_) {}
    }
  }

  Future<void> shareImageBytes(
    Uint8List bytes, {
    required String summaryText,
    String mimeType = 'image/jpeg',
  }) async {
    final tempDir = await getTemporaryDirectory();
    final ext = mimeType.contains('png') ? 'png' : 'jpg';
    final file = File(
      p.join(
        tempDir.path,
        'chairvision_share_${DateTime.now().millisecondsSinceEpoch}.$ext',
      ),
    );
    await file.writeAsBytes(bytes, flush: true);
    try {
      await Share.shareXFiles([
        XFile(file.path, mimeType: mimeType),
      ], text: summaryText);
    } finally {
      // Allow share sheet to read briefly before cleaning temp files in later sweep.
    }
  }

  Future<void> shareTextSummary(DetectResponseModel response) async {
    await Share.share(buildTextSummary(response));
  }

  String buildTextSummary(DetectResponseModel r) {
    final mean = AppFormatters.percent(r.result.confidenceStatistics.mean);
    final label = r.isPreview ? ' [PREVIEW MODE]' : '';
    return [
      'ChairVision Scan Summary$label',
      'Chairs detected: ${r.result.totalChairs}',
      'Mean confidence: $mean',
      'Profile: ${AppFormatters.profileLabel(r.processing.requestedProfile)} (${r.processing.selectedStrategy}, imgsz=${r.processing.inferenceResolution})',
      'DIP mode: ${AppFormatters.modeLabel(r.processing.dipMode)}',
      'Processing time: ${AppFormatters.millis(r.timingsMs.total)}',
      'Timestamp: ${DateTime.now().toIso8601String()}',
      'Note: Confidence is not verified detection accuracy.',
    ].join('\n');
  }
}
