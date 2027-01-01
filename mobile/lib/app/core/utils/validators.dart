class AppValidators {
  const AppValidators._();

  static String? validateBackendUrl(String? raw) {
    final value = (raw ?? '').trim();
    if (value.isEmpty) {
      return 'Enter a backend URL (e.g., http://192.168.100.224:8000).';
    }
    final uri = Uri.tryParse(value);
    if (uri == null || !uri.hasScheme || !uri.hasAuthority) {
      return 'Enter a valid URL including http:// or https://.';
    }
    if (uri.scheme != 'http' && uri.scheme != 'https') {
      return 'Only http:// and https:// URLs are supported.';
    }
    if (uri.host.isEmpty) {
      return 'Backend URL must include a valid host or IP address.';
    }
    return null;
  }

  static String normalizeBaseUrl(String raw) {
    var trimmed = raw.trim();
    while (trimmed.endsWith('/')) {
      trimmed = trimmed.substring(0, trimmed.length - 1);
    }
    return trimmed;
  }
}
