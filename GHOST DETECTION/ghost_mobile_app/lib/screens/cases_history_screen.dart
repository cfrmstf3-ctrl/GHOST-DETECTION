import 'package:flutter/material.dart';
import 'package:share_plus/share_plus.dart';

import '../models/alert_model.dart';
import '../services/store_client.dart';
import 'live_feed_screen.dart';

/// Ekran 3: Vaka Geçmişi ve Kanıt İndirme / WhatsApp ile Paylaş
/// Doğrulanmış hırsızlık vakalarının filtrelendiği ve MP4'ün tek tuşla indirildiği ekran.
class CasesHistoryScreen extends StatefulWidget {
  final StoreClient client;
  const CasesHistoryScreen({super.key, required this.client});

  @override
  State<CasesHistoryScreen> createState() => _CasesHistoryScreenState();
}

class _CasesHistoryScreenState extends State<CasesHistoryScreen> {
  String? _busyId;

  Future<void> _downloadAndShare(GhostAlert al) async {
    setState(() => _busyId = al.id);
    final file = await widget.client.downloadClipFile(al.id);
    if (!mounted) return;
    setState(() => _busyId = null);
    if (file == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Video dosyası indirilemedi (henüz hazır olmayabilir).')),
      );
      return;
    }
    await Share.shareXFiles(
      [XFile(file.path, mimeType: 'video/mp4')],
      text: 'Ghost Detection Kanıt • ${al.cameraName} • ${al.timestamp} (${al.caseId})',
    );
  }

  @override
  Widget build(BuildContext context) {
    final confirmed = widget.client.alerts.where((a) => a.isConfirmed).toList();
    if (confirmed.isEmpty) {
      return const Center(
        child: Padding(
          padding: EdgeInsets.all(28),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.folder_copy_outlined, size: 58, color: Color(0xFF5E6C84)),
              SizedBox(height: 12),
              Text(
                'Henüz doğrulanmış vaka yok',
                style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700, color: Colors.white),
              ),
              SizedBox(height: 6),
              Text(
                '"Hırsızlık Doğrulandı" veya "Kanıt Olarak Sakla" işaretlenen tüm klipler burada süresiz saklanır.',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 13, color: Color(0xFF94A3B8)),
              ),
            ],
          ),
        ),
      );
    }

    return ListView.builder(
      padding: const EdgeInsets.fromLTRB(14, 12, 14, 24),
      itemCount: confirmed.length,
      itemBuilder: (ctx, i) {
        final al = confirmed[i];
        final busy = _busyId == al.id;
        return Container(
          margin: const EdgeInsets.only(bottom: 14),
          decoration: BoxDecoration(
            color: const Color(0xFF101522),
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: const Color(0xFF20293C)),
          ),
          clipBehavior: Clip.antiAlias,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(14, 12, 14, 8),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('${al.cameraName} • ${al.timestamp}', style: const TextStyle(fontWeight: FontWeight.w800, color: Colors.white)),
                        if (al.claimedBy.isNotEmpty)
                          Text('İlgilenen: ${al.claimedBy}', style: const TextStyle(fontSize: 12, color: Color(0xFF4ADE80))),
                      ],
                    ),
                    if (al.caseId.isNotEmpty)
                      Text(al.caseId, style: const TextStyle(color: Color(0xFFD8B4FE), fontWeight: FontWeight.w700, fontSize: 12)),
                  ],
                ),
              ),
              if (al.isVideoReady) LoopingClipPlayer(url: widget.client.clipUrl(al.id), headers: widget.client.authHeaders),
              Padding(
                padding: const EdgeInsets.all(12),
                child: SizedBox(
                  width: double.infinity,
                  height: 46,
                  child: ElevatedButton.icon(
                    onPressed: (busy || !al.isVideoReady) ? null : () => _downloadAndShare(al),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF6366F1),
                      foregroundColor: Colors.white,
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(11)),
                    ),
                    icon: busy
                        ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                        : const Icon(Icons.share_rounded, size: 20),
                    label: Text(
                      busy ? 'MP4 İndiriliyor…' : 'Videoyu İndir / WhatsApp ile Paylaş',
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
