import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../../core/theme/app_spacing.dart';
import '../../core/utils/formatters.dart';
import '../../data/models/detection_models.dart';
import '../../data/services/scan_session_service.dart';
import '../../routes/app_routes.dart';
import '../../shared/widgets/common_widgets.dart';

class DetectionDetailsView extends StatefulWidget {
  const DetectionDetailsView({super.key});

  @override
  State<DetectionDetailsView> createState() => _DetectionDetailsViewState();
}

class _DetectionDetailsViewState extends State<DetectionDetailsView> {
  final _session = Get.find<ScanSessionService>();
  String _sortMode = 'number'; // number | conf_desc | conf_asc

  List<DetectionItemModel> _sorted(List<DetectionItemModel> items) {
    final copy = List<DetectionItemModel>.from(items);
    switch (_sortMode) {
      case 'conf_desc':
        copy.sort((a, b) => b.confidence.compareTo(a.confidence));
      case 'conf_asc':
        copy.sort((a, b) => a.confidence.compareTo(b.confidence));
      default:
        copy.sort((a, b) => a.chairNumber.compareTo(b.chairNumber));
    }
    return copy;
  }

  @override
  Widget build(BuildContext context) {
    final res = _session.lastDetection.value;
    if (res == null || res.result.detections.isEmpty) {
      return Scaffold(
        appBar: AppBar(title: const Text('Detection Details')),
        body: const EmptyStateView(
          icon: Icons.inbox_outlined,
          title: 'No Detections',
          message: 'There are no chair detections to inspect for this scan.',
        ),
      );
    }

    final items = _sorted(res.result.detections);
    return Scaffold(
      appBar: AppBar(
        title: Text('Detections (${items.length})'),
        actions: [
          PopupMenuButton<String>(
            tooltip: 'Sort detections',
            icon: const Icon(Icons.sort_rounded),
            onSelected: (v) => setState(() => _sortMode = v),
            itemBuilder: (_) => const [
              PopupMenuItem(value: 'number', child: Text('Chair Number')),
              PopupMenuItem(
                value: 'conf_desc',
                child: Text('Confidence (High → Low)'),
              ),
              PopupMenuItem(
                value: 'conf_asc',
                child: Text('Confidence (Low → High)'),
              ),
            ],
          ),
        ],
      ),
      body: ListView.separated(
        padding: const EdgeInsets.all(AppSpacing.lg),
        itemCount: items.length,
        separatorBuilder: (_, _) => const SizedBox(height: AppSpacing.sm),
        itemBuilder: (context, index) {
          final d = items[index];
          return Card(
            child: ListTile(
              leading: CircleAvatar(child: Text('${d.chairNumber}')),
              title: Text(
                'Chair ${d.chairNumber.toString().padLeft(2, '0')} • ${AppFormatters.percent(d.confidence)}',
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                'Box: ${d.bbox.width.round()}×${d.bbox.height.round()} px • Center: (${d.bbox.centerX.round()}, ${d.bbox.centerY.round()})',
              ),
              trailing: const Icon(Icons.center_focus_strong_rounded),
              onTap: () {
                _session.selectedChairId.value = d.id;
                Get.toNamed(AppRoutes.imageViewer);
              },
            ),
          );
        },
      ),
    );
  }
}
