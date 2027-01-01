import 'package:flutter/material.dart';

/// Original programmatic ChairVision mark: chair silhouette inside CV scan brackets.
class ChairVisionLogo extends StatelessWidget {
  const ChairVisionLogo({super.key, this.size = 56});

  final double size;

  @override
  Widget build(BuildContext context) {
    final primary = Theme.of(context).colorScheme.primary;
    return SizedBox(
      width: size,
      height: size,
      child: CustomPaint(painter: _ChairVisionLogoPainter(primary: primary)),
    );
  }
}

class _ChairVisionLogoPainter extends CustomPainter {
  _ChairVisionLogoPainter({required this.primary});
  final Color primary;

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final bgPaint = Paint()..color = primary;
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTWH(0, 0, w, h),
        Radius.circular(w * 0.24),
      ),
      bgPaint,
    );

    final bracketPaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.72)
      ..strokeWidth = w * 0.045
      ..strokeCap = StrokeCap.round
      ..style = PaintingStyle.stroke;

    final bp = w * 0.17;
    final bl = w * 0.15;
    final corners = [
      (Offset(bp, bp), 1.0, 1.0),
      (Offset(w - bp, bp), -1.0, 1.0),
      (Offset(bp, h - bp), 1.0, -1.0),
      (Offset(w - bp, h - bp), -1.0, -1.0),
    ];
    for (final (origin, dx, dy) in corners) {
      canvas.drawLine(
        origin,
        Offset(origin.dx + dx * bl, origin.dy),
        bracketPaint,
      );
      canvas.drawLine(
        origin,
        Offset(origin.dx, origin.dy + dy * bl),
        bracketPaint,
      );
    }

    final fg = Paint()..color = Colors.white;
    // Backrest
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTWH(w * 0.34, h * 0.27, w * 0.32, h * 0.22),
        Radius.circular(w * 0.05),
      ),
      fg,
    );
    // Seat
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTWH(w * 0.29, h * 0.53, w * 0.42, h * 0.085),
        Radius.circular(w * 0.035),
      ),
      fg,
    );
    // Legs
    final legPaint = Paint()
      ..color = Colors.white
      ..strokeWidth = w * 0.05
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(
      Offset(w * 0.36, h * 0.61),
      Offset(w * 0.33, h * 0.77),
      legPaint,
    );
    canvas.drawLine(
      Offset(w * 0.64, h * 0.61),
      Offset(w * 0.67, h * 0.77),
      legPaint,
    );
  }

  @override
  bool shouldRepaint(covariant _ChairVisionLogoPainter oldDelegate) =>
      oldDelegate.primary != primary;
}
