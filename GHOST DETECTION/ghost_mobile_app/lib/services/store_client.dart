import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:google_sign_in/google_sign_in.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:web_socket_channel/io.dart';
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
  bool adsEnabled = true;
  String googleEmail = '';
  String googleDisplayName = '';
  String googlePhotoUrl = '';

  bool get isGoogleSignedIn => googleEmail.isNotEmpty || googleDisplayName.isNotEmpty;

  final List<GhostAlert> alerts = [];
  WebSocketChannel? _ws;
  Timer? _reconnectTimer;
  StreamSubscription? _fsSub;
  StreamSubscription? _storeDocSub;

  bool get isPaired => deviceToken.isNotEmpty && (lanUrl.isNotEmpty || tunnelUrl.isNotEmpty);

  /// The device token travels only in this header, never in a URL (proxy/tunnel logs).
  Map<String, String> get authHeaders => {'X-Device-Token': deviceToken};

  /// Anonymous Firebase Auth uid; the store PC registers it under stores/{id}/members so
  /// Firestore rules let only paired phones read that store's alerts.
  Future<String> _firebaseUid() async {
    if (!firebaseReady) return '';
    try {
      final auth = FirebaseAuth.instance;
      final user = auth.currentUser ?? (await auth.signInAnonymously()).user;
      return user?.uid ?? '';
    } catch (_) {
      return '';
    }
  }

  Future<void> init({required bool firebaseAvailable}) async {
    firebaseReady = firebaseAvailable;
    final sp = await SharedPreferences.getInstance();
    storeId = sp.getString('store_id') ?? '';
    storeName = sp.getString('store_name') ?? 'Ghost Detection Pro';
    staffName = sp.getString('staff_name') ?? '';
    lanUrl = sp.getString('lan_url') ?? '';
    tunnelUrl = sp.getString('tunnel_url') ?? '';
    deviceToken = sp.getString('device_token') ?? '';
    googleEmail = sp.getString('google_email') ?? '';
    googleDisplayName = sp.getString('google_name') ?? '';
    googlePhotoUrl = sp.getString('google_photo') ?? '';
    if (firebaseReady) {
      final cur = FirebaseAuth.instance.currentUser;
      if (cur != null && !cur.isAnonymous) {
        googleEmail = cur.email ?? googleEmail;
        googleDisplayName = cur.displayName ?? googleDisplayName;
        googlePhotoUrl = cur.photoURL ?? googlePhotoUrl;
      }
    }
    if (isPaired) {
      await resolveBestBaseUrl();
      await _refreshRemoteAdConfig();
      await fetchAlerts();
      connectLive();
      _syncFcmTokenSilently();
      _listenFirestoreIfReady();
    }
    notifyListeners();
  }

  Future<void> _refreshRemoteAdConfig() async {
    if (activeBaseUrl.isEmpty) return;
    try {
      final r = await http.get(Uri.parse('$activeBaseUrl/api/firebase/web-config')).timeout(const Duration(seconds: 4));
      if (r.statusCode == 200) {
        final j = jsonDecode(r.body) as Map<String, dynamic>;
        final ads = j['ads'] as Map<String, dynamic>?;
        if (ads != null && ads.containsKey('enabled')) {
          adsEnabled = ads['enabled'] == true;
          notifyListeners();
        }
      }
    } catch (_) {}
  }

  /// Firebase Google Sign-In (`ghost-detection-2413b`): links the staff Google account cleanly.
  Future<String?> signInWithGoogle() async {
    if (!firebaseReady) {
      return 'Firebase bağlantısı hazır değil.';
    }
    try {
      final gUser = await GoogleSignIn(scopes: ['email', 'profile']).signIn();
      if (gUser == null) return null; // cancelled by user
      final gAuth = await gUser.authentication;
      final cred = GoogleAuthProvider.credential(
        accessToken: gAuth.accessToken,
        idToken: gAuth.idToken,
      );
      final userCred = await FirebaseAuth.instance.signInWithCredential(cred);
      final u = userCred.user;
      googleEmail = u?.email ?? gUser.email;
      googleDisplayName = u?.displayName ?? gUser.displayName ?? '';
      googlePhotoUrl = u?.photoURL ?? gUser.photoUrl ?? '';
      if (staffName.isEmpty && googleDisplayName.isNotEmpty) {
        staffName = googleDisplayName;
      }
      final sp = await SharedPreferences.getInstance();
      await sp.setString('google_email', googleEmail);
      await sp.setString('google_name', googleDisplayName);
      await sp.setString('google_photo', googlePhotoUrl);
      if (staffName.isNotEmpty) await sp.setString('staff_name', staffName);
      notifyListeners();
      return null;
    } catch (e) {
      return 'Google ile giriş başarısız: $e';
    }
  }

  Future<void> signOutGoogle() async {
    try {
      await GoogleSignIn().signOut();
      if (firebaseReady) await FirebaseAuth.instance.signOut();
    } catch (_) {}
    googleEmail = '';
    googleDisplayName = '';
    googlePhotoUrl = '';
    final sp = await SharedPreferences.getInstance();
    await sp.remove('google_email');
    await sp.remove('google_name');
    await sp.remove('google_photo');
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

    // Probe LAN (fast 900ms) and Remote Tunnel (2600ms) concurrently
    final lanClean = lanUrl.trim().replaceAll(RegExp(r'/$'), '');
    final tunClean = tunnelUrl.trim().replaceAll(RegExp(r'/$'), '');
    final results = await Future.wait<String?>([
      if (lanClean.isNotEmpty) probe(lanClean, 900),
      if (tunClean.isNotEmpty && tunClean != lanClean) probe(tunClean, 2600),
    ]);

    for (final ok in results) {
      if (ok != null && ok.isNotEmpty) {
        activeBaseUrl = ok;
        return ok;
      }
    }
    activeBaseUrl = tunClean.isNotEmpty ? tunClean : lanClean;
    return activeBaseUrl;
  }

  String clipUrl(String alertId) => '$activeBaseUrl/clips/$alertId.mp4';
  String bodyPhotoUrl(String alertId) => '$activeBaseUrl/media/alert/$alertId/body.jpg';

  /// One-second QR or Remote Link pairing: works on BOTH 4G/5G (tunnel) and Store Wi-Fi (LAN) — no same-Wi-Fi required!
  Future<String?> pairFromQr(String rawQr, {String customStaffName = ''}) async {
    final uri = Uri.tryParse(rawQr.trim());
    if (uri == null || !uri.queryParameters.containsKey('pair')) {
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

    String fcm = '';
    if (firebaseReady) {
      try {
        await FirebaseMessaging.instance.requestPermission();
        fcm = (await FirebaseMessaging.instance.getToken()) ?? '';
      } catch (_) {}
    }
    final fbUid = await _firebaseUid();

    // Race all candidate endpoints (4G/5G tunnel + local store Wi-Fi LAN) concurrently so pairing works on ANY network!
    final endpoints = <String>[];
    for (final ep in [parsedTunnel, originBase, parsedLan]) {
      final clean = ep.trim().replaceAll(RegExp(r'/$'), '');
      if (clean.isNotEmpty && !endpoints.contains(clean)) endpoints.add(clean);
    }

    Future<Map<String, dynamic>> tryPair(String base) async {
      final res = await http
          .post(
            Uri.parse('$base/api/mobile/pair'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'pair_code': pairCode,
              'device_name': customStaffName.trim(),
              'fcm_token': fcm,
              'firebase_uid': fbUid,
            }),
          )
          .timeout(const Duration(seconds: 6));
      final j = jsonDecode(res.body) as Map<String, dynamic>;
      if (res.statusCode == 200 && j['ok'] == true) {
        return {'ok': true, 'base': base, 'data': j};
      }
      return {'ok': false, 'rejected': true, 'error': (j['error'] ?? 'Eşleştirme reddedildi').toString()};
    }

    Map<String, dynamic>? winner;
    String? rejectedErr;
    try {
      winner = await Future.any<Map<String, dynamic>>(
        endpoints.map((ep) async {
          final r = await tryPair(ep);
          if (r['ok'] == true) return r;
          if (r['rejected'] == true) rejectedErr = r['error']?.toString();
          throw Exception('pair_failed');
        }),
      );
    } catch (_) {
      winner = null;
    }

    if (winner != null && winner['ok'] == true) {
      final base = winner['base'].toString();
      final j = winner['data'] as Map<String, dynamic>;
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
    if (rejectedErr != null && rejectedErr!.isNotEmpty) {
      return rejectedErr;
    }
    return 'Mağaza bilgisayarına bağlanılamadı. Bilgisayarda Uzaktan Erişim Tünelinin açık olduğundan veya aynı Wi-Fi ağında olduğunuzdan emin olun.';
  }

  Future<void> _syncFcmTokenSilently() async {
    if (!firebaseReady || !isPaired) return;
    try {
      await FirebaseMessaging.instance.requestPermission();
      final fcm = await FirebaseMessaging.instance.getToken();
      final fbUid = await _firebaseUid();
      if (activeBaseUrl.isNotEmpty && ((fcm ?? '').isNotEmpty || fbUid.isNotEmpty)) {
        await http.post(
          Uri.parse('$activeBaseUrl/api/mobile/fcm-token'),
          headers: {'Content-Type': 'application/json', ...authHeaders},
          body: jsonEncode({'fcm_token': fcm ?? '', 'firebase_uid': fbUid}),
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
    final uri = Uri.parse('$wsBase/ws/mobile');
    try {
      _ws = IOWebSocketChannel.connect(uri, headers: authHeaders);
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
      }, onError: (_) => _retryFirestoreLater());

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
      }, onError: (_) => _retryFirestoreLater());
    } catch (_) {}
  }

  /// Membership (stores/{id}/members/{uid}) is written asynchronously by the store PC right
  /// after pairing, so the first listen may be denied; retry instead of giving up silently.
  Timer? _fsRetryTimer;
  void _retryFirestoreLater() {
    _fsRetryTimer?.cancel();
    _fsRetryTimer = Timer(const Duration(seconds: 20), _listenFirestoreIfReady);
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
    final r = await http.get(Uri.parse(clipUrl(alertId)), headers: authHeaders);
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
    if (firebaseReady) {
      try {
        await FirebaseAuth.instance.signOut();
      } catch (_) {}
    }
    final sp = await SharedPreferences.getInstance();
    await sp.clear();
    deviceToken = '';
    alerts.clear();
    notifyListeners();
  }
}
