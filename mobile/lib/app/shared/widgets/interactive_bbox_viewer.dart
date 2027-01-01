import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../core/utils/image_utils.dart';
import '../../data/models/detection_models.dart';

/// Interactive pinch-zoom viewer that draws bounding boxes ONLY over the
/// EXIF-normalized original image (never over the backend banner image).
class InteractiveBBoxViewer extends StatefulWidget {
  const InteractiveBBoxViewer({
    super.key,
    required this.imageBytes,
    this.detections = const [],
    this.originalWidth,
    this.originalHeight,
    this.showOverlays = false,
    this.selectedChairId,
    this.onChairSelected,
  });

  final Uint8List imageBytes;
  final List<DetectionItemModel> detections;
  final int? originalWidth;
  final int? originalHeight;
  final bool showOverlays;
  final String? selectedChairId;
  final ValueChanged<DetectionItemModel>? onChairSelected;

  @override
  State<InteractiveBBoxViewer> createState() => _InteractiveBBoxViewerState();
}

class _InteractiveBBoxViewerState extends State<InteractiveBBoxViewer> {
  final TransformationController _transform = TransformationController();

  @override
  void dispose() {
    _transform.dispose();
    super.dispose();
  }

  void _resetZoom() => _transform.value = Matrix4.identity();

  @override
  Widget build(BuildContext context) {
    return Stack(
      children: [
        LayoutBuilder(
          builder: (context, constraints) {
            final size = Size(constraints.maxWidth, constraints.maxHeight);
            return InteractiveViewer(
              transformationController: _transform,
              minScale: 1.0,
              maxScale: 5.0,
              child: GestureDetector(
                onTapUp: (widget.showOverlays && widget.onChairSelected != null)
                    ? (details) => _handleTap(details.localPosition, size)
                    : null,
                child: SizedBox(
                  width: size.width,
                  height: size.height,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      Image.memory(
                        widget.imageBytes,
                        fit: BoxFit.contain,
                        gaplessPlayback: true,
                      ),
                      if (widget.showOverlays &&
                          widget.detections.isNotEmpty &&
                          (widget.originalWidth ?? 0) > 0 &&
                          (widget.originalHeight ?? 0) > 0)
                        CustomPaint(
                          painter: _BBoxOverlayPainter(
                            detections: widget.detections,
                            imageWidth: widget.originalWidth!.toDouble(),
                            imageHeight: widget.originalHeight!.toDouble(),
                            selectedChairId: widget.selectedChairId,
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
        Positioned(
          right: 12,
          bottom: 12,
          child: FloatingActionButton.small(
            heroTag: null,
            tooltip: 'Reset zoom',
            onPressed: _resetZoom,
            child: const Icon(Icons.fit_screen_rounded),
          ),
        ),
      ],
    );
  }

  void _handleTap(Offset pos, Size displaySize) {
    final iw = (widget.originalWidth ?? 0).toDouble();
    final ih = (widget.originalHeight ?? 0).toDouble();
    if (iw <= 0 || ih <= 0) return;

    for (final det in widget.detections.reversed) {
      final rect = CoordinateMapper.mapBoxToDisplay(
        x1: det.bbox.x1,
        y1: det.bbox.y1,
        x2: det.bbox.x2,
        y2: det.bbox.y2,
        imageWidth: iw,
        imageHeight: ih,
        displaySize: displaySize,
      );
      if (rect.contains(pos)) {
        widget.onChairSelected?.call(det);
        return;
      }
    }
  }
}

class _BBoxOverlayPainter extends CustomPainter {
  _BBoxOverlayPainter({
    required this.detections,
    required this.imageWidth,
    required this.imageHeight,
    this.selectedChairId,
  });

  final List<DetectionItemModel> detections;
  final double imageWidth;
  final double imageHeight;
  final String? selectedChairId;

  @override
  void paint(Canvas canvas, Size size) {
    for (final det in detections) {
      final rect = CoordinateMapper.mapBoxToDisplay(
        x1: det.bbox.x1,
        y1: det.bbox.y1,
        x2: det.bbox.x2,
        y2: det.bbox.y2,
        imageWidth: imageWidth,
        imageHeight: imageHeight,
        displaySize: size,
      );
      final isSelected = det.id == selectedChairId;
      final strokeColor = isSelected
          ? const Color(0xFFFFD43B)
          : const Color(0xFF2ECC71);
      final paint = Paint()
        ..color = strokeColor
        ..strokeWidth = isSelected ? 3.2 : 1.8
        ..style = PaintingStyle.stroke;
      canvas.drawRect(rect, paint);

      if (isSelected) {
        canvas.drawRect(
          rect,
          Paint()..color = strokeColor.withValues(alpha: 0.16),
        );
      }

      final label = '#${det.chairNumber} ${(det.confidence * 100).round()}%';
      final tp = TextPainter(
        text: TextSpan(
          text: label,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 10,
            fontWeight: FontWeight.w700,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final bgRect = Rect.fromLTWH(
        rect.left.clamp(0, (size.width - tp.width - 6).clamp(0, size.width)),
        (rect.top - tp.height - 4).clamp(
          0,
          (size.height - tp.height - 4).clamp(0, size.height),
        ),
        tp.width + 6,
        tp.height + 4,
      );
      canvas.drawRect(
        bgRect,
        Paint()
          ..color = isSelected
              ? const Color(0xFFB58900)
              : const Color(0xFF16733E),
      );
      tp.paint(canvas, Offset(bgRect.left + 3, bgRect.top + 2));
    }
  }

  @override
  bool shouldRepaint(covariant _BBoxOverlayPainter oldDelegate) =>
      oldDelegate.detections != detections ||
      oldDelegate.selectedChairId != selectedChairId;
}
