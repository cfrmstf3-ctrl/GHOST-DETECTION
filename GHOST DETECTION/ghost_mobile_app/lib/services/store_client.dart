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
  Timer? _connectTimeout;
  StreamSubscription? _fsSub;
  StreamSubscription? _storeDocSub;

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
      connectLive();
      unawaited(fetchAlerts());
      unawaited(_syncFcmTokenSilently());
      _listenFirestoreIfReady();
    }
    notifyListeners();
  }

  /// Race store LAN Wi-Fi and public Cloudflare Tunnel in parallel so 4G/5G works instantly (no same-Wi-Fi needed).
  Future<String> resolveBestBaseUrl() async {
    final cands = <String>[];
    for (final raw in [tunnelUrl, lanUrl]) {
      final b = raw.trim().replaceAll(RegExp(r'/$'), '');
      if (b.isNotEmpty && !cands.contains(b)) cands.add(b);
    }
    if (cands.isEmpty) return '';

    Future<String?> probe(String base, int timeoutMs) async {
      try {
        final r = await http.get(Uri.parse('$base/health')).timeout(Duration(milliseconds: timeoutMs));
        if (r.statusCode == 200) return base;
      } catch (_) {}
      return null;
    }

    final reachable = await _raceHealthyBases(cands, probe);
    if (reachable != null) {
      activeBaseUrl = reachable;
      return reachable;
    }

    final lanClean = lanUrl.trim().replaceAll(RegExp(r'/$'), '');
    final tunClean = tunnelUrl.trim().replaceAll(RegExp(r'/$'), '');
    activeBaseUrl = tunClean.isNotEmpty ? tunClean : lanClean;
    return activeBaseUrl;
  }

  Future<String?> _raceHealthyBases(
    List<String> bases,
    Future<String?> Function(String, int) probe,
  ) async {
    if (bases.isEmpty) return null;
    final completer = Completer<String?>();
    var pending = bases.length;

    for (final base in bases) {
      final timeoutMs = base.startsWith('http://') ? 900 : 2600;
      probe(base, timeoutMs).then((reachable) {
        if (reachable != null && !completer.isCompleted) {
          completer.complete(reachable);
          return;
        }
        pending--;
        if (pending == 0 && !completer.isCompleted) completer.complete(null);
      });
    }
    return completer.future.timeout(
      const Duration(milliseconds: 2900),
      onTimeout: () => null,
    );
  }

  bool _isAllowedEndpoint(String raw) {
    final uri = Uri.tryParse(raw.trim());
    if (uri == null || uri.host.isEmpty || uri.userInfo.isNotEmpty) return false;
    if (uri.scheme == 'https') return true;
    if (uri.scheme != 'http') return false;

    final host = uri.host.toLowerCase();
    if (host == 'localhost' || host.endsWith('.local')) return true;
    final address = InternetAddress.tryParse(host);
    if (address == null) return false;
    if (address.isLoopback || address.isLinkLocal) return true;
    final bytes = address.rawAddress;
    if (bytes.length == 4) {
      return bytes[0] == 10 ||
          (bytes[0] == 172 && bytes[1] >= 16 && bytes[1] <= 31) ||
          (bytes[0] == 192 && bytes[1] == 168);
    }
    return bytes.isNotEmpty && (bytes[0] & 0xfe) == 0xfc;
  }

  String clipUrl(String alertId) => '$activeBaseUrl/clips/$alertId.mp4?device_token=${Uri.encodeComponent(deviceToken)}';
  String bodyPhotoUrl(String alertId) => '$activeBaseUrl/media/alert/$alertId/body.jpg?device_token=${Uri.encodeComponent(deviceToken)}';

  /// One-second QR or Remote Link pairing: works on BOTH 4G/5G (tunnel) and Store Wi-Fi (LAN) — no same-Wi-Fi required!
  Future<String?> pairFromQr(String rawQr, {String customStaffName = ''}) async {
    final uri = Uri.tryParse(rawQr.trim());
    if (uri == null || (uri.queryParameters['pair'] ?? '').isEmpty) {
      return 'Geçersiz mağaza QR kodu veya bağlantısı. Mağaza bilgisayarındaki QR kodu okutun ya da bağlantıyı yapıştırın.';
    }
    final pairCode = uri.queryParameters['pair'] ?? '';
    final originBase = '${uri.scheme}://${uri.host}${uri.hasPort ? ':${uri.port}' : ''}';
    final parsedLan = (uri.queryParameters['lan'] ?? '').trim().isNotEmpty
        ? uri.queryParameters['lan']!.trim()
        : (originBase.contains('trycloudflare.com') || uri.scheme == 'https' ? '' : originBase);
    final parsedTunnel = (uri.queryParameters['tunnel'] ?? '').trim().isNotEmpty
        ? uri.queryParameters['tunnel']!.trim()
        : (originBase.contains('trycloudflare.com') || uri.scheme == 'https' ? originBase : '');
    final parsedStore = uri.queryParameters['store'] ?? '';

    // QR payloads may only send pairing data to HTTPS endpoints or private LAN HTTP hosts.
    final endpoints = <String>[];
    for (final ep in [parsedTunnel, originBase, parsedLan]) {
      final clean = ep.trim().replaceAll(RegExp(r'/$'), '');
      if (clean.isNotEmpty && _isAllowedEndpoint(clean) && !endpoints.contains(clean)) {
        endpoints.add(clean);
      }
    }
    if (endpoints.isEmpty) {
      return 'QR kodunda güvenli bir mağaza adresi bulunamadı. Mağaza panelindeki QR kodu yeniden okutun.';
    }

    Future<Map<String, dynamic>> tryPair(String base) async {
      final res = await http
          .post(
            Uri.parse('$base/api/mobile/pair'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'pair_code': pairCode,
              'device_name': customStaffName.trim(),
              'fcm_token': '',
            }),
          )
          .timeout(const Duration(seconds: 6));
      final j = jsonDecode(res.body) as Map<String, dynamic>;
      if (res.statusCode == 200 && j['ok'] == true) {
        return {'ok': true, 'base': base, 'data': j};
      }
      return {'ok': false, 'rejected': true, 'error': (j['error'] ?? 'Eşleştirme reddedildi').toString()};
    }

    Future<String?> probe(String base, int timeoutMs) async {
      try {
        final response = await http.get(Uri.parse('$base/health')).timeout(Duration(milliseconds: timeoutMs));
        return response.statusCode == 200 ? base : null;
      } catch (_) {
        return null;
      }
    }

    final reachableBase = await _raceHealthyBases(endpoints, probe);
    if (reachableBase == null) {
      return 'Mağaza bilgisayarına erişilemedi. Telefonda 4G/5G tünelinin açık olduğundan emin olun; tünel yoksa aynı yerel ağ gerekir.';
    }

    Map<String, dynamic> paired;
    try {
      paired = await tryPair(reachableBase);
    } catch (_) {
      return 'Mağaza sunucusuna ulaşıldı ancak eşleştirme tamamlanamadı. QR kodunu yenileyip tekrar deneyin.';
    }
    if (paired['ok'] == true) {
      final j = paired['data'] as Map<String, dynamic>;
      final dev = (j['device'] as Map<String, dynamic>?) ?? {};
      deviceToken = (dev['token'] ?? '').toString();
      staffName = (dev['name'] ?? customStaffName).toString();
      storeName = (j['store_name'] ?? 'Mağaza').toString();
      storeId = (j['store_id'] ?? parsedStore).toString();
      lanUrl = (j['lan_url'] ?? parsedLan).toString();
      tunnelUrl = (j['tunnel_url'] ?? parsedTunnel).toString();
      activeBaseUrl = reachableBase;

      final sp = await SharedPreferences.getInstance();
      await sp.setString('store_id', storeId);
      await sp.setString('store_name', storeName);
      await sp.setString('staff_name', staffName);
      await sp.setString('lan_url', lanUrl);
      await sp.setString('tunnel_url', tunnelUrl);
      await sp.setString('device_token', deviceToken);

      connectLive();
      _listenFirestoreIfReady();
      unawaited(fetchAlerts());
      unawaited(_syncFcmTokenSilently());
      notifyListeners();
      return null; // success
    }
    return (paired['error'] ?? 'Eşleştirme reddedildi').toString();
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
    _connectTimeout?.cancel();
    connected = false;
    if (!isPaired || activeBaseUrl.isEmpty) return;

    final wsBase = activeBaseUrl.replaceFirst('https://', 'wss://').replaceFirst('http://', 'ws://');
    final uri = Uri.parse('$wsBase/ws/mobile?device_token=${Uri.encodeComponent(deviceToken)}');
    try {
      final channel = WebSocketChannel.connect(uri);
      _ws = channel;
      _connectTimeout = Timer(const Duration(seconds: 8), () {
        if (identical(_ws, channel) && !connected) {
          channel.sink.close();
          _scheduleReconnect();
        }
      });
      channel.stream.listen(
        (raw) {
          if (!connected) {
            connected = true;
            _connectTimeout?.cancel();
          }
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
    _connectTimeout?.cancel();
    notifyListeners();
    _reconnectTimer?.cancel();
    _reconnectTimer = Timer(const Duration(seconds: 3), () async {
      await resolveBestBaseUrl();
      connectLive();
    });
  }

  void _listenFirestoreIfReady() {
    _fsSub?.cancel();
    _storeDocSub?.cancel();
    if (!firebaseReady || storeId.isEmpty) return;
    try {
      // Auto-discover refreshed Cloudflare Tunnel URL from Firestore if store PC restarted!
      _storeDocSub = FirebaseFirestore.instance.collection('stores').doc(storeId).snapshots().listen((doc) async {
        final d = doc.data();
        if (d == null) return;
        final freshTunnel = (d['tunnel_url'] ?? '').toString().trim().replaceAll(RegExp(r'/$'), '');
        if (freshTunnel.isNotEmpty && freshTunnel != tunnelUrl) {
          tunnelUrl = freshTunnel;
          final sp = await SharedPreferences.getInstance();
          await sp.setString('tunnel_url', tunnelUrl);
          if (!connected) {
            await resolveBestBaseUrl();
            connectLive();
          }
          notifyListeners();
        }
      });

      _fsSub = FirebaseFirestore.instance
          .collection('stores')
          .doc(storeId)
          .collection('alerts')
          .snapshots()
          .listen((snap) {
        for (final doc in snap.docs) {
          final d = doc.data();
          final idx = alerts.indexWhere((a) => a.id == doc.id);
          if (idx >= 0) {
            if ((d['claimed_by'] ?? '').toString().isNotEmpty) {
              alerts[idx].claimedBy = d['claimed_by'].toString();
              alerts[idx].claimedAt = (d['claimed_at'] ?? '').toString();
            }
            if ((d['tunnel_url'] ?? '').toString().isNotEmpty && tunnelUrl != d['tunnel_url'].toString()) {
              tunnelUrl = d['tunnel_url'].toString();
            }
          } else if ((d['id'] ?? doc.id).toString().isNotEmpty) {
            alerts.insert(0, GhostAlert.fromJson({...d, 'id': d['id'] ?? doc.id}));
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
    _storeDocSub?.cancel();
    _reconnectTimer?.cancel();
    _connectTimeout?.cancel();
    final sp = await SharedPreferences.getInstance();
    await sp.clear();
    deviceToken = '';
    alerts.clear();
    notifyListeners();
  }
}
