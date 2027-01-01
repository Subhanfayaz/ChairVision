import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../data/services/scan_session_service.dart';
import '../../shared/widgets/interactive_bbox_viewer.dart';

class ImageViewerView extends StatelessWidget {
  const ImageViewerView({super.key});

  @override
  Widget build(BuildContext context) {
    final session = Get.find<ScanSessionService>();
    final bytes =
        session.selectedImageBytes.value ?? session.decodedAnnotatedBytes.value;
    final res = session.lastDetection.value;

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: Colors.black,
        foregroundColor: Colors.white,
        title: const Text('Interactive Viewer'),
      ),
      body: bytes == null
          ? const Center(
              child: Text(
                'No image available.',
                style: TextStyle(color: Colors.white),
              ),
            )
          : InteractiveBBoxViewer(
              imageBytes: bytes,
              detections: res?.result.detections ?? const [],
              originalWidth: res?.imageInformation.originalWidth,
              originalHeight: res?.imageInformation.originalHeight,
              showOverlays:
                  res != null && session.selectedImageBytes.value != null,
              selectedChairId: session.selectedChairId.value,
              onChairSelected: (d) {
                session.selectedChairId.value = d.id;
                Get.snackbar(
                  'Chair ${d.chairNumber.toString().padLeft(2, '0')}',
                  'Confidence: ${(d.confidence * 100).toStringAsFixed(1)}%',
                  snackPosition: SnackPosition.BOTTOM,
                  duration: const Duration(seconds: 2),
                );
              },
            ),
    );
  }
}
