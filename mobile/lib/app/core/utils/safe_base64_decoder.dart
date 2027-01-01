import 'dart:convert';
import 'dart:typed_data';

class SafeBase64Decoder {
  const SafeBase64Decoder._();

  static Uint8List? tryDecode(String? base64String) {
    if (base64String == null || base64String.trim().isEmpty) {
      return null;
    }
    try {
      var normalized = base64String.trim();
      final commaIdx = normalized.indexOf(',');
      if (normalized.startsWith('data:') && commaIdx != -1) {
        normalized = normalized.substring(commaIdx + 1);
      }
      normalized = normalized.replaceAll(RegExp(r'\s+'), '');
      return base64Decode(normalized);
    } catch (_) {
      return null;
    }
  }
}
