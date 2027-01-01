import 'package:flutter/painting.dart';

/// Maps original-image bounding boxes into widget display coordinates
/// accounting for [BoxFit.contain] letterboxing.
class CoordinateMapper {
  const CoordinateMapper._();

  static Rect mapBoxToDisplay({
    required double x1,
    required double y1,
    required double x2,
    required double y2,
    required double imageWidth,
    required double imageHeight,
    required Size displaySize,
  }) {
    if (imageWidth <= 0 ||
        imageHeight <= 0 ||
        displaySize.width <= 0 ||
        displaySize.height <= 0) {
      return Rect.zero;
    }
    final scaleX = displaySize.width / imageWidth;
    final scaleY = displaySize.height / imageHeight;
    final scale = scaleX < scaleY ? scaleX : scaleY;

    final renderedW = imageWidth * scale;
    final renderedH = imageHeight * scale;
    final offsetX = (displaySize.width - renderedW) / 2.0;
    final offsetY = (displaySize.height - renderedH) / 2.0;

    return Rect.fromLTRB(
      offsetX + x1 * scale,
      offsetY + y1 * scale,
      offsetX + x2 * scale,
      offsetY + y2 * scale,
    );
  }
}
