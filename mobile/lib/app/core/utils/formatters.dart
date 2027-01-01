class AppFormatters {
  const AppFormatters._();

  static String percent(double? value, {int decimals = 1}) {
    if (value == null || value.isNaN || value.isInfinite) return '—';
    return '${(value * 100).toStringAsFixed(decimals)}%';
  }

  static String millis(double? ms) {
    if (ms == null || ms.isNaN || ms.isInfinite) return '—';
    if (ms >= 1000) return '${(ms / 1000).toStringAsFixed(2)} s';
    return '${ms.toStringAsFixed(0)} ms';
  }

  static String bytes(int? byteCount) {
    if (byteCount == null || byteCount < 0) return '—';
    if (byteCount < 1024) return '$byteCount B';
    if (byteCount < 1024 * 1024) {
      return '${(byteCount / 1024).toStringAsFixed(1)} KB';
    }
    return '${(byteCount / (1024 * 1024)).toStringAsFixed(2)} MB';
  }

  static String dimensions(int? width, int? height) {
    if (width == null || height == null) return '—';
    return '$width × $height';
  }

  static String signedInt(int value) => value >= 0 ? '+$value' : '$value';

  static String signedPercent(double? delta) {
    if (delta == null || delta.isNaN || delta.isInfinite) return '—';
    final pct = delta * 100;
    final prefix = pct >= 0 ? '+' : '';
    return '$prefix${pct.toStringAsFixed(1)}%';
  }

  static String profileLabel(String profile) => switch (profile.toLowerCase()) {
    'fast' => 'Fast',
    'balanced' => 'Balanced',
    'high_accuracy' => 'High Accuracy',
    'auto' => 'Auto',
    _ => profile,
  };

  static String modeLabel(String mode) => switch (mode.toLowerCase()) {
    'original' => 'Original',
    'balanced' => 'Balanced',
    'low_light' => 'Low Light',
    'adaptive' => 'Adaptive',
    _ => mode,
  };

  static String algorithmLabel(String name) => switch (name.toLowerCase()) {
    'none' => 'None (No enhancement needed)',
    'resize_aspect_ratio' => 'Aspect-Ratio Resize',
    'gaussian_denoise' => 'Gaussian Noise Reduction',
    'bilateral_filter' => 'Bilateral Filtering',
    'clahe_lab' => 'CLAHE (LAB Luminance)',
    'adaptive_gamma' => 'Adaptive Gamma Correction',
    'unsharp_mask' => 'Thresholded Unsharp Masking',
    'canny_edge_detection' => 'Canny Edge Detection',
    'morphological_edge_analysis' => 'Morphological Opening & Closing',
    _ => name.replaceAll('_', ' '),
  };

  static String algorithmExplanation(String name) => switch (name
      .toLowerCase()) {
    'gaussian_denoise' => 'Applies isotropic Gaussian smoothing to suppress high-frequency and impulse noise spikes before contrast enhancement.',
    'bilateral_filter' => 'Edge-preserving spatial and intensity-range filtering that reduces sensor grain while keeping chair outlines sharp.',
    'clahe_lab' => 'Contrast Limited Adaptive Histogram Equalization applied strictly to the CIELAB L-channel so color hues stay natural.',
    'adaptive_gamma' => 'Nonlinear power-law brightness curve computed from mean luminance to lift dark shadows or compress bright highlights.',
    'unsharp_mask' => 'Adds thresholded high-frequency detail back to blurry regions without amplifying noise in flat walls.',
    'canny_edge_detection' => 'Multi-stage gradient edge extractor with median-adaptive hysteresis thresholds (analysis only, never YOLO input).',
    'morphological_edge_analysis' => 'Directional morphological opening removes stray speckles while square closing bridges small edge gaps.',
    'resize_aspect_ratio' => 'Downscales oversized inputs with anti-aliased interpolation while preserving exact aspect ratios.',
    _ => 'Digital image processing stage applied by the ChairVision backend.',
  };
}
