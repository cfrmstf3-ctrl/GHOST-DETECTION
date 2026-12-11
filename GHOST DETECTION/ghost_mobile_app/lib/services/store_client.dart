import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/alert_model.dart';

/// Zero-Cost Edge Client:
///  - Prefers local store PC over Wi-Fi (`lanUrl`, 0 TL bandwidth, instant MP4).
///  - Automatically falls back to free Cloudflare Tunnel (`tunnelUrl`) on 4G/5G mobile data.
///  - Syncs live alerts & "Ben Ilgileniyorum" via WebSocket + optional Firebase FCM/Firestore Spark.
class StoreClient extends ChangeNotifier {
  String storeId = '';
  String storeName = 'Ghost Detection Pro';
  String staffName = '';
  String lanUrl = '';
  String tunnelUrl = '';
  String activeBaseUrl = '';
  String deviceToken = '';
  bool connected = false;
  bool firebaseReady = false;

  final List<GhostAlert> alerts = [];
  WebSocketChannel? _ws;
  Timer? _reconnectTimer;
  StreamSubscription? _fsSub;

  bool get isPaired => deviceToken.isNotEmpty && (lanUrl.isNotEmpty || tunnelUrl.isNotEmpty);

  Future<void> init({required bool firebaseAvailable}) async {
    firebaseReady = firebaseAvailable;
    final sp = await SharedPreferences.getInstance();
    storeId = sp.getString('store_id') ?? '';
    storeName = sp.getString('store_name') ?? 'Ghost Detection Pro';
    staffName = sp.getString('staff_name') ?? '';
    lanUrl = sp.getString('lan_url') ?? '';
    tunnelUrl = sp.getString('tunnel_url') ?? '';
    deviceToken = sp.getString('device_token') ?? '';
    if (isPaired) {
      await resolveBestBaseUrl();
      await fetchAlerts();
      connectLive();
      _syncFcmTokenSilently();
      _listenFirestoreIfReady();
    }
    notifyListeners();
  }

  /// Prefer store LAN Wi-Fi; automatically fall back to free Cloudflare Tunnel when on 4G/5G.
  Future<String> resolveBestBaseUrl() async {
    for (final cand in [lanUrl, tunnelUrl]) {
      final base = cand.trim().replaceAll(RegExp(r'/$'), '');
      if (base.isEmpty) continue;
      try {
        final r = await http.get(Uri.parse('$base/health')).timeout(const Duration(milliseconds: 1400));
        if (r.statusCode == 200) {
          activeBaseUrl = base;
          return base;
        }
      } catch (_) {}
    }
    activeBaseUrl = (lanUrl.isNotEmpty ? lanUrl : tunnelUrl).replaceAll(RegExp(r'/$'), '');
    return activeBaseUrl;
  }

  String clipUrl(String alertId) => '$activeBaseUrl/clips/$alertId.mp4?device_token=${Uri.encodeComponent(deviceToken)}';
  String bodyPhotoUrl(String alertId) => '$activeBaseUrl/media/alert/$alertId/body.jpg?device_token=${Uri.encodeComponent(deviceToken)}';

  /// One-second QR pairing: parses `http://<LAN_IP>:8080/mobile?pair=CODE&tunnel=...&store=...`
  Future<String?> pairFromQr(String rawQr, {String customStaffName = ''}) async {
    final uri = Uri.tryParse(rawQr.trim());
    if (uri == null || !uri.queryParameters.containsKey('pair')) {
      return 'Geçersiz mağaza QR kodu. Mağaza bilgisayarındaki QR kodu okutun.';
    }
    final pairCode = uri.queryParameters['pair'] ?? '';
    final parsedLan = '${uri.scheme}://${uri.host}${uri.hasPort ? ':${uri.port}' : ''}';
    final parsedTunnel = uri.queryParameters['tunnel'] ?? '';
    final parsedStore = uri.queryParameters['store'] ?? '';

    String fcm = '';
    if (firebaseReady) {
      try {
        await FirebaseMessaging.instance.requestPermission();
        fcm = (await FirebaseMessaging.instance.getToken()) ?? '';
      } catch (_) {}
    }

    for (final base in [parsedLan, parsedTunnel].where((e) => e.isNotEmpty)) {
      try {
        final res = await http
            .post(
              Uri.parse('$base/api/mobile/pair'),
              headers: {'Content-Type': 'application/json'},
              body: jsonEncode({
                'pair_code': pairCode,
                'device_name': customStaffName.trim(),
                'fcm_token': fcm,
              }),
            )
            .timeout(const Duration(seconds: 5));
        final j = jsonDecode(res.body) as Map<String, dynamic>;
        if (res.statusCode == 200 && j['ok'] == true) {
          final dev = (j['device'] as Map<String, dynamic>?) ?? {};
          deviceToken = (dev['token'] ?? '').toString();
          staffName = (dev['name'] ?? customStaffName).toString();
          storeName = (j['store_name'] ?? 'Mağaza').toString();
          storeId = (j['store_id'] ?? parsedStore).toString();
          lanUrl = (j['lan_url'] ?? parsedLan).toString();
          tunnelUrl = (j['tunnel_url'] ?? parsedTunnel).toString();
          activeBaseUrl = base;

          final sp = await SharedPreferences.getInstance();
          await sp.setString('store_id', storeId);
          await sp.setString('store_name', storeName);
          await sp.setString('staff_name', staffName);
          await sp.setString('lan_url', lanUrl);
          await sp.setString('tunnel_url', tunnelUrl);
          await sp.setString('device_token', deviceToken);

          await fetchAlerts();
          connectLive();
          _listenFirestoreIfReady();
          notifyListeners();
          return null; // success
        }
        return (j['error'] ?? 'Eşleştirme reddedildi').toString();
      } catch (_) {}
    }
    return 'Mağaza bilgisayarına bağlanılamadı. Telefonun mağaza Wi-Fi ağına bağlı olduğundan emin olun.';
  }

  Future<void> _syncFcmTokenSilently() async {
    if (!firebaseReady || !isPaired) return;
    try {
      await FirebaseMessaging.instance.requestPermission();
      final fcm = await FirebaseMessaging.instance.getToken();
      if (fcm != null && fcm.isNotEmpty && activeBaseUrl.isNotEmpty) {
        await http.post(
          Uri.parse('$activeBaseUrl/api/mobile/fcm-token'),
          headers: {'Content-Type': 'application/json', 'X-Device-Token': deviceToken},
          body: jsonEncode({'fcm_token': fcm}),
        );
      }
    } catch (_) {}
  }

  Future<void> fetchAlerts() async {
    if (!isPaired) return;
    if (activeBaseUrl.isEmpty) await resolveBestBaseUrl();
    try {
      final r = await http
          .get(Uri.parse('$activeBaseUrl/alerts'), headers: {'X-Device-Token': deviceToken})
          .timeout(const Duration(seconds: 4));
      if (r.statusCode == 200) {
        final j = jsonDecode(r.body) as Map<String, dynamic>;
        final list = (j['alerts'] as List? ?? []).map((e) => GhostAlert.fromJson(e as Map<String, dynamic>)).toList();
        alerts
          ..clear()
          ..addAll(list);
        notifyListeners();
      }
    } catch (_) {}
  }

  void connectLive() {
    _ws?.sink.close();
    _reconnectTimer?.cancel();
    if (!isPaired || activeBaseUrl.isEmpty) return;

    final wsBase = activeBaseUrl.replaceFirst('https://', 'wss://').replaceFirst('http://', 'ws://');
    final uri = Uri.parse('$wsBase/ws/mobile?device_token=${Uri.encodeComponent(deviceToken)}');
    try {
      _ws = WebSocketChannel.connect(uri);
      connected = true;
      notifyListeners();
      _ws!.stream.listen(
        (raw) {
          try {
            final msg = jsonDecode(raw.toString()) as Map<String, dynamic>;
            final typ = msg['type'];
            if (typ == 'init') {
              final list = (msg['alerts'] as List? ?? []).map((e) => GhostAlert.fromJson(e as Map<String, dynamic>)).toList();
              alerts
                ..clear()
                ..addAll(list);
            } else if (typ == 'alert' && msg['data'] is Map<String, dynamic>) {
              final incoming = GhostAlert.fromJson(msg['data'] as Map<String, dynamic>);
              alerts.removeWhere((a) => a.id == incoming.id);
              alerts.insert(0, incoming);
            } else if (typ == 'video_ready') {
              final idx = alerts.indexWhere((a) => a.id == msg['id']);
              if (idx >= 0) {
                alerts[idx].videoStatus = (msg['video_status'] ?? 'ready').toString();
                alerts[idx].videoDurationSec = double.tryParse('${msg['video_duration_sec'] ?? 10}') ?? 10.0;
              }
            } else if (typ == 'claim' && msg['data'] is Map<String, dynamic>) {
              final d = msg['data'] as Map<String, dynamic>;
              for (final a in alerts) {
                if (a.id == d['id'] || (d['case_id'] != null && d['case_id'] != '' && a.caseId == d['case_id'])) {
                  a.claimedBy = (d['claimed_by'] ?? '').toString();
                  a.claimedAt = (d['claimed_at'] ?? '').toString();
                }
              }
            } else if (typ == 'feedback') {
              final idx = alerts.indexWhere((a) => a.id == msg['id']);
              if (idx >= 0) {
                alerts[idx].status = (msg['status'] ?? alerts[idx].status).toString();
                if (msg['false_alarm_reason'] != null) alerts[idx].falseAlarmReason = msg['false_alarm_reason'].toString();
              }
            }
            notifyListeners();
          } catch (_) {}
        },
        onDone: _scheduleReconnect,
        onError: (_) => _scheduleReconnect(),
      );
    } catch (_) {
      _scheduleReconnect();
    }
  }

  void _scheduleReconnect() {
    connected = false;
    notifyListeners();
    _reconnectTimer?.cancel();
    _reconnectTimer = Timer(const Duration(seconds: 3), () async {
      await resolveBestBaseUrl();
      connectLive();
    });
  }

  void _listenFirestoreIfReady() {
    _fsSub?.cancel();
    if (!firebaseReady || storeId.isEmpty) return;
    try {
      _fsSub = FirebaseFirestore.instance
          .collection('stores')
          .doc(storeId)
          .collection('alerts')
          .snapshots()
          .listen((snap) {
        for (final doc in snap.docs) {
          final d = doc.data();
          final idx = alerts.indexWhere((a) => a.id == doc.id);
          if (idx >= 0 && (d['claimed_by'] ?? '').toString().isNotEmpty) {
            alerts[idx].claimedBy = d['claimed_by'].toString();
            alerts[idx].claimedAt = (d['claimed_at'] ?? '').toString();
          }
        }
        notifyListeners();
      });
    } catch (_) {}
  }

  /// "Ben Ilgileniyorum" -> instant sync to store PC + all staff phones (+ Firestore Spark)
  Future<void> claimAlert(String alertId) async {
    await resolveBestBaseUrl();
    final r = await http.post(
      Uri.parse('$activeBaseUrl/alerts/$alertId/claim'),
      headers: {'Content-Type': 'application/json', 'X-Device-Token': deviceToken},
      body: jsonEncode({'staff_name': staffName}),
    );
    if (r.statusCode == 200) {
      final idx = alerts.indexWhere((a) => a.id == alertId);
      if (idx >= 0) {
        alerts[idx].claimedBy = staffName.isEmpty ? 'Personel' : staffName;
        notifyListeners();
      }
    }
  }

  /// Confirmed / Keep Evidence / False Alarm with structured reason
  Future<void> sendFeedback(String alertId, String verdict, {String reason = ''}) async {
    await resolveBestBaseUrl();
    final r = await http.post(
      Uri.parse('$activeBaseUrl/alerts/$alertId/feedback'),
      headers: {'Content-Type': 'application/json', 'X-Device-Token': deviceToken},
      body: jsonEncode({'verdict': verdict, 'reason': reason}),
    );
    if (r.statusCode == 200) {
      final idx = alerts.indexWhere((a) => a.id == alertId);
      if (idx >= 0) {
        alerts[idx].status = verdict == 'confirmed' ? 'caught' : verdict;
        if (verdict == 'confirmed' || verdict == 'keep_evidence') alerts[idx].keepEvidence = true;
        if (reason.isNotEmpty) alerts[idx].falseAlarmReason = reason;
        notifyListeners();
      }
    }
  }

  /// Download 10s MP4 clip directly from store PC / Cloudflare Tunnel for Gallery or WhatsApp sharing
  Future<File?> downloadClipFile(String alertId) async {
    await resolveBestBaseUrl();
    final r = await http.get(Uri.parse(clipUrl(alertId)), headers: {'X-Device-Token': deviceToken});
    if (r.statusCode != 200 || r.bodyBytes.isEmpty) return null;
    final dir = await getTemporaryDirectory();
    final f = File('${dir.path}/ghost_kanit_$alertId.mp4');
    await f.writeAsBytes(r.bodyBytes, flush: true);
    return f;
  }

  Future<void> unpair() async {
    _ws?.sink.close();
    _fsSub?.cancel();
    final sp = await SharedPreferences.getInstance();
    await sp.clear();
    deviceToken = '';
    alerts.clear();
    notifyListeners();
  }
}
