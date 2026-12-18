import 'package:flutter/material.dart';
import 'package:video_player/video_player.dart';

import '../models/alert_model.dart';
import '../services/store_client.dart';

/// Ekran 2: Canlı Alarm Akışı (Ana Ekran)
/// - 10 sn yeşil odak daireli döngüsel video oynatıcı (sessiz otomatik oynar, dokununca büyür)
/// - İki büyük buton: "Ben İlgileniyorum" (tüm çalışanlarda kart yeşile döner) + "Yanlış Alarm"
class LiveFeedScreen extends StatelessWidget {
  final StoreClient client;
  const LiveFeedScreen({super.key, required this.client});

  @override
  Widget build(BuildContext context) {
    final list = client.alerts.where((a) => a.status != 'false_alarm').toList();
    return RefreshIndicator(
      onRefresh: () async {
        await client.resolveBestBaseUrl();
        await client.fetchAlerts();
      },
      child: list.isEmpty
          ? ListView(
              children: const [
                SizedBox(height: 120),
                Icon(Icons.verified_user_rounded, size: 64, color: Color(0xFF22C55E)),
                SizedBox(height: 14),
                Text(
                  'Şu an bekleyen şüpheli hareket yok',
                  textAlign: TextAlign.center,
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700, color: Colors.white),
                ),
                SizedBox(height: 6),
                Text(
                  'Yeni bir hareket algılandığında 10 saniyelik yeşil odak videosuyla anında bildirim gelir.',
                  textAlign: TextAlign.center,
                  style: TextStyle(fontSize: 13, color: Color(0xFF94A3B8)),
                ),
              ],
            )
          : ListView.builder(
              padding: const EdgeInsets.fromLTRB(14, 12, 14, 24),
              itemCount: list.length,
              itemBuilder: (ctx, i) => _AlertCard(alert: list[i], client: client),
            ),
    );
  }
}

class _AlertCard extends StatelessWidget {
  final GhostAlert alert;
  final StoreClient client;
  const _AlertCard({required this.alert, required this.client});

  void _showFalseAlarmSheet(BuildContext context) {
    showModalBottomSheet(
      context: context,
      backgroundColor: const Color(0xFF101522),
      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(18))),
      builder: (ctx) => Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Yanlış Alarm Sebebi Seçin', style: TextStyle(fontSize: 16, fontWeight: FontWeight.w800, color: Colors.white)),
            const SizedBox(height: 6),
            const Text('Bu seçim mağaza bilgisayarındaki yapay zekâyı otomatik eğitir.', style: TextStyle(fontSize: 12.5, color: Color(0xFF94A3B8))),
            const SizedBox(height: 12),
            ...kFalseAlarmReasons.map(
              (r) => ListTile(
                contentPadding: EdgeInsets.zero,
                leading: const Icon(Icons.label_outline, color: Color(0xFF38BDF8)),
                title: Text(r, style: const TextStyle(color: Colors.white, fontSize: 14)),
                onTap: () {
                  Navigator.pop(ctx);
                  client.sendFeedback(alert.id, 'false_alarm', reason: r);
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final claimed = alert.isClaimed;
    final cardBorder = claimed ? const Color(0xFF22C55E) : (alert.isConfirmed ? const Color(0xFF38BDF8) : const Color(0xFFE11D48));
    final cardBg = claimed ? const Color(0xFF0E2219) : const Color(0xFF101522);

    return Container(
      margin: const EdgeInsets.only(bottom: 14),
      decoration: BoxDecoration(
        color: cardBg,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: cardBorder, width: claimed ? 2.0 : 1.4),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // Header: Camera Name + Time + Case Badge
          Padding(
            padding: const EdgeInsets.fromLTRB(14, 12, 14, 8),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '${alert.cameraName} • ${alert.timestamp.length >= 16 ? alert.timestamp.substring(11, 16) : alert.timestamp}',
                        style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w800, color: Colors.white),
                      ),
                      const SizedBox(height: 2),
                      Text(alert.reason, style: const TextStyle(fontSize: 12.5, color: Color(0xFF94A3B8))),
                    ],
                  ),
                ),
                if (alert.caseId.isNotEmpty)
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                    decoration: BoxDecoration(
                      color: const Color(0x28A855F7),
                      borderRadius: BorderRadius.circular(999),
                      border: Border.all(color: const Color(0xFF8B5CF6)),
                    ),
                    child: Text(
                      alert.caseAlertCount > 1 ? '${alert.caseId} (${alert.caseAlertCount})' : alert.caseId,
                      style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w700, color: Color(0xFFD8B4FE)),
                    ),
                  ),
              ],
            ),
          ),

          // Looping 10s Oxania Video Player (auto-plays muted, tap to fullscreen) or Snapshot while encoding
          if (alert.isVideoReady)
            LoopingClipPlayer(url: client.clipUrl(alert.id), headers: client.authHeaders)
          else
            Stack(
              alignment: Alignment.bottomCenter,
              children: [
                Image.network(
                  client.bodyPhotoUrl(alert.id),
                  headers: client.authHeaders,
                  height: 210,
                  width: double.infinity,
                  fit: BoxFit.contain,
                  errorBuilder: (_, __, ___) => const SizedBox(
                    height: 160,
                    child: Center(child: CircularProgressIndicator()),
                  ),
                ),
                Container(
                  width: double.infinity,
                  color: Colors.black54,
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: const Text(
                    '10 sn yeşil odak videosu hazırlanıyor…',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: Color(0xFFF59E0B), fontSize: 12, fontWeight: FontWeight.w600),
                  ),
                ),
              ],
            ),

          // Team Claim Status Banner
          if (claimed)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 9),
              color: const Color(0x2E22C55E),
              child: Text(
                '✓ ${alert.claimedBy} ilgileniyor (${alert.claimedAt})',
                style: const TextStyle(color: Color(0xFF4ADE80), fontWeight: FontWeight.w800, fontSize: 13.5),
              ),
            ),

          // Two Big Action Buttons (+ Confirm Theft button once claimed)
          Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              children: [
                Row(
                  children: [
                    Expanded(
                      child: SizedBox(
                        height: 48,
                        child: ElevatedButton.icon(
                          onPressed: claimed ? null : () => client.claimAlert(alert.id),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF16A34A),
                            disabledBackgroundColor: const Color(0xFF14532D),
                            foregroundColor: Colors.white,
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(11)),
                          ),
                          icon: const Icon(Icons.visibility_rounded, size: 20),
                          label: Text(claimed ? 'Sahiplenildi' : 'Ben İlgileniyorum', style: const TextStyle(fontWeight: FontWeight.w700)),
                        ),
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: SizedBox(
                        height: 48,
                        child: OutlinedButton.icon(
                          onPressed: () => _showFalseAlarmSheet(context),
                          style: OutlinedButton.styleFrom(
                            foregroundColor: const Color(0xFFFCA5A5),
                            side: const BorderSide(color: Color(0xFF475569)),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(11)),
                          ),
                          icon: const Icon(Icons.close_rounded, size: 20),
                          label: const Text('Yanlış Alarm', style: TextStyle(fontWeight: FontWeight.w700)),
                        ),
                      ),
                    ),
                  ],
                ),
                if (claimed && !alert.isConfirmed) ...[
                  const SizedBox(height: 8),
                  SizedBox(
                    width: double.infinity,
                    height: 42,
                    child: ElevatedButton.icon(
                      onPressed: () => client.sendFeedback(alert.id, 'confirmed'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF6366F1),
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                      icon: const Icon(Icons.verified_rounded, size: 18),
                      label: const Text('Hırsızlık Doğrulandı — Kanıtı Sakla', style: TextStyle(fontWeight: FontWeight.w700)),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Auto-playing muted looping 10s MP4 player; tapping opens full-screen playback.
class LoopingClipPlayer extends StatefulWidget {
  final String url;
  final Map<String, String> headers;
  const LoopingClipPlayer({super.key, required this.url, this.headers = const {}});

  @override
  State<LoopingClipPlayer> createState() => _LoopingClipPlayerState();
}

class _LoopingClipPlayerState extends State<LoopingClipPlayer> {
  VideoPlayerController? _ctrl;
  bool _ready = false;

  @override
  void initState() {
    super.initState();
    _ctrl = VideoPlayerController.networkUrl(Uri.parse(widget.url), httpHeaders: widget.headers)
      ..setLooping(true)
      ..setVolume(0)
      ..initialize().then((_) {
        if (!mounted) return;
        _ctrl?.play();
        setState(() => _ready = true);
      });
  }

  @override
  void dispose() {
    _ctrl?.dispose();
    super.dispose();
  }

  void _openFullscreen() {
    if (_ctrl == null || !_ready) return;
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => Scaffold(
          backgroundColor: Colors.black,
          appBar: AppBar(backgroundColor: Colors.black, title: const Text('10 sn Kanıt Videosu')),
          body: Center(
            child: AspectRatio(
              aspectRatio: _ctrl!.value.aspectRatio,
              child: VideoPlayer(_ctrl!),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    if (!_ready || _ctrl == null) {
      return const SizedBox(
        height: 200,
        child: ColoredBox(color: Colors.black, child: Center(child: CircularProgressIndicator())),
      );
    }
    return GestureDetector(
      onTap: _openFullscreen,
      child: Stack(
        alignment: Alignment.topRight,
        children: [
          AspectRatio(aspectRatio: _ctrl!.value.aspectRatio, child: VideoPlayer(_ctrl!)),
          Container(
            margin: const EdgeInsets.all(8),
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
            decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(6)),
            child: const Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(Icons.fullscreen, color: Color(0xFF4BEB5F), size: 16),
                SizedBox(width: 4),
                Text('Büyüt', style: TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.w700)),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
