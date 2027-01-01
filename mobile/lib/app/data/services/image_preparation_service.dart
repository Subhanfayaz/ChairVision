import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_image_compress/flutter_image_compress.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

import '../../core/config/api_config.dart';

class PreparedImage {
  const PreparedImage({
    required this.filePath,
    required this.originalPath,
    required this.format,
    required this.width,
    required this.height,
    required this.fileSizeBytes,
    required this.wasConverted,
    required this.wasCompressed,
    required this.isTempFile,
    this.warnings = const [],
  });

  final String filePath;
  final String originalPath;
  final String format;
  final int width;
  final int height;
  final int fileSizeBytes;
  final bool wasConverted;
  final bool wasCompressed;
  final bool isTempFile;
  final List<String> warnings;

  int get totalPixels => width * height;
}

class ImagePreparationException implements Exception {
  const ImagePreparationException(this.message);
  final String message;

  @override
  String toString() => message;
}

/// Validates actual image format bytes, converts HEIC/HEIF/MPO to single-frame
/// JPEG natively, strips EXIF metadata, and preserves native resolution
/// whenever within backend limits (15 MB / 25 MP).
class ImagePreparationService {
  static String detectFormat(Uint8List bytes) {
    if (bytes.length < 12) return 'UNKNOWN';
    // JPEG: FF D8 FF (check for MPO marker APP2 'MPF\0' too)
    if (bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
      if (_containsAscii(bytes, 'MPF\x00', maxScan: 4096)) {
        return 'MPO';
      }
      return 'JPEG';
    }
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (bytes[0] == 0x89 &&
        bytes[1] == 0x50 &&
        bytes[2] == 0x4E &&
        bytes[3] == 0x47) {
      return 'PNG';
    }
    // WEBP: RIFF....WEBP
    if (bytes[0] == 0x52 &&
        bytes[1] == 0x49 &&
        bytes[2] == 0x46 &&
        bytes[3] == 0x46 &&
        bytes[8] == 0x57 &&
        bytes[9] == 0x45 &&
        bytes[10] == 0x42 &&
        bytes[11] == 0x50) {
      return 'WEBP';
    }
    // HEIC / HEIF ISO BMFF ftyp box
    if (bytes[4] == 0x66 &&
        bytes[5] == 0x74 &&
        bytes[6] == 0x79 &&
        bytes[7] == 0x70) {
      final brand = String.fromCharCodes(bytes.sublist(8, 12)).toLowerCase();
      if (brand.contains('hei') ||
          brand.contains('mif') ||
          brand.contains('msf') ||
          brand.contains('hev')) {
        return 'HEIC';
      }
    }
    return 'UNKNOWN';
  }

  static bool _containsAscii(
    Uint8List bytes,
    String needle, {
    int maxScan = 4096,
  }) {
    final limit = bytes.length < maxScan ? bytes.length : maxScan;
    final pattern = needle.codeUnits;
    outer:
    for (var i = 0; i <= limit - pattern.length; i++) {
      for (var j = 0; j < pattern.length; j++) {
        if (bytes[i + j] != pattern[j]) continue outer;
      }
      return true;
    }
    return false;
  }

  static bool isJpegBytes(Uint8List bytes) =>
      bytes.length >= 3 &&
      bytes[0] == 0xFF &&
      bytes[1] == 0xD8 &&
      bytes[2] == 0xFF;

  Future<PreparedImage> prepare(
    String inputPath, {
    int maxBytes = ApiConfig.maxUploadBytes,
    int maxPixels = ApiConfig.maxImagePixels,
  }) async {
    final file = File(inputPath);
    if (!await file.exists()) {
      throw const ImagePreparationException(
        'Selected image file no longer exists.',
      );
    }

    final rawBytes = await file.readAsBytes();
    if (rawBytes.isEmpty) {
      throw const ImagePreparationException('Selected image file is empty.');
    }

    final format = detectFormat(rawBytes);
    final warnings = <String>[];
    final supportedDirect =
        format == 'JPEG' || format == 'PNG' || format == 'WEBP';

    // Measure native dimensions if decodable directly.
    int width = 0;
    int height = 0;
    try {
      final codec = await ui.instantiateImageCodec(rawBytes);
      final frame = await codec.getNextFrame();
      width = frame.image.width;
      height = frame.image.height;
      frame.image.dispose();
      codec.dispose();
    } catch (_) {
      // HEIC/MPO may require native plugin conversion before Flutter codec reads it.
    }

    final needsConversion =
        !supportedDirect || format == 'HEIC' || format == 'MPO';
    final exceedsBytes = rawBytes.length > maxBytes;
    final exceedsPixels =
        width > 0 && height > 0 && (width * height) > maxPixels;

    if (!needsConversion && !exceedsBytes && !exceedsPixels) {
      if (width == 0 || height == 0) {
        throw const ImagePreparationException(
          'Could not decode image dimensions.',
        );
      }
      return PreparedImage(
        filePath: inputPath,
        originalPath: inputPath,
        format: format,
        width: width,
        height: height,
        fileSizeBytes: rawBytes.length,
        wasConverted: false,
        wasCompressed: false,
        isTempFile: false,
      );
    }

    // Native conversion / conservative compression preserving native resolution first.
    final tempDir = await getTemporaryDirectory();
    final qualitySteps = [92, 85, 78];
    var minWidth = 0;
    var minHeight = 0;
    if (exceedsPixels && width > 0 && height > 0) {
      final scale = (maxPixels * 0.95 / (width * height));
      final sqrtScale = _sqrtApprox(scale);
      minWidth = (width * sqrtScale).round().clamp(640, width);
      minHeight = (height * sqrtScale).round().clamp(640, height);
      warnings.add(
        'Image exceeded 25 MP backend limit and was resized conservatively to fit.',
      );
    }

    for (final q in qualitySteps) {
      final outPath = p.join(
        tempDir.path,
        'cv_prepared_${DateTime.now().microsecondsSinceEpoch}_q$q.jpg',
      );
      final result = await FlutterImageCompress.compressAndGetFile(
        inputPath,
        outPath,
        quality: q,
        minWidth: minWidth > 0 ? minWidth : 10000,
        minHeight: minHeight > 0 ? minHeight : 10000,
        format: CompressFormat.jpeg,
        keepExif: false,
        autoCorrectionAngle: true,
      );
      if (result == null) {
        continue;
      }
      final outBytes = await File(result.path).readAsBytes();
      if (!isJpegBytes(outBytes)) {
        await _safeDelete(result.path);
        continue;
      }

      if (outBytes.length <= maxBytes) {
        final codec = await ui.instantiateImageCodec(outBytes);
        final frame = await codec.getNextFrame();
        final outW = frame.image.width;
        final outH = frame.image.height;
        frame.image.dispose();
        codec.dispose();

        if (outW * outH <= maxPixels) {
          if (needsConversion) {
            warnings.add('Converted $format image to single-frame JPEG.');
          } else if (q < 92) {
            warnings.add(
              'Applied conservative JPEG compression (q=$q) to meet 15 MB limit.',
            );
          }
          return PreparedImage(
            filePath: result.path,
            originalPath: inputPath,
            format: 'JPEG',
            width: outW,
            height: outH,
            fileSizeBytes: outBytes.length,
            wasConverted: needsConversion,
            wasCompressed: true,
            isTempFile: true,
            warnings: warnings,
          );
        }
        await _safeDelete(result.path);
      } else {
        await _safeDelete(result.path);
      }
    }

    throw const ImagePreparationException(
      'Unable to convert or compress this image within backend limits (15 MB / 25 MP). '
      'Please choose a JPEG, PNG, or WEBP photograph.',
    );
  }

  double _sqrtApprox(double value) {
    if (value <= 0) return 0;
    var x = value;
    for (var i = 0; i < 8; i++) {
      x = 0.5 * (x + value / x);
    }
    return x;
  }

  Future<void> cleanupTemp(PreparedImage? img) async {
    if (img != null && img.isTempFile) {
      await _safeDelete(img.filePath);
    }
  }

  Future<void> _safeDelete(String filePath) async {
    try {
      final f = File(filePath);
      if (await f.exists()) {
        await f.delete();
      }
    } catch (_) {}
  }
}
