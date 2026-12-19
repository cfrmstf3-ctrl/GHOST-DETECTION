import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/material.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

import 'firebase_options.dart';
import 'screens/cases_history_screen.dart';
import 'screens/live_feed_screen.dart';
import 'screens/qr_setup_screen.dart';
import 'services/ad_service.dart';
import 'services/store_client.dart';

const AndroidNotificationChannel _ghostHighChannel = AndroidNotificationChannel(
  'ghost_alerts_high',
  'Şüpheli Hareket Alarmları',
  description: 'Mağaza güvenlik kameralarından gelen anlık yüksek öncelikli uyarılar.',
  importance: Importance.max,
  playSound: true,
  enableVibration: true,
);

final FlutterLocalNotificationsPlugin _localNotif = FlutterLocalNotificationsPlugin();

@pragma('vm:entry-point')
Future<void> _fcmBackgroundHandler(RemoteMessage message) async {
  try {
    await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
  } catch (_) {}
}

Future<void> _initHighPriorityPushChannel() async {
  try {
    const initSettings = InitializationSettings(
      android: AndroidInitializationSettings('@mipmap/ic_launcher'),
      iOS: DarwinInitializationSettings(),
    );
    await _localNotif.initialize(initSettings);
    await _localNotif
        .resolvePlatformSpecificImplementation<AndroidFlutterLocalNotificationsPlugin>()
        ?.createNotificationChannel(_ghostHighChannel);
    await FirebaseMessaging.instance.setForegroundNotificationPresentationOptions(
      alert: true,
      badge: true,
      sound: true,
    );
    FirebaseMessaging.onMessage.listen((RemoteMessage msg) {
      final n = msg.notification;
      if (n == null) return;
      _localNotif.show(
        n.hashCode,
        n.title ?? 'Ghost Detection Pro',
        n.body ?? 'Yeni şüpheli hareket tespit edildi.',
        NotificationDetails(
          android: AndroidNotificationDetails(
            _ghostHighChannel.id,
            _ghostHighChannel.name,
            channelDescription: _ghostHighChannel.description,
            importance: Importance.max,
            priority: Priority.high,
            playSound: true,
            enableVibration: true,
          ),
          iOS: const DarwinNotificationDetails(presentAlert: true, presentSound: true),
        ),
      );
    });
  } catch (_) {}
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  bool firebaseOk = false;
  try {
    await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
    FirebaseMessaging.onBackgroundMessage(_fcmBackgroundHandler);
    await _initHighPriorityPushChannel();
    firebaseOk = true;
  } catch (_) {
    // Runs cleanly in pure local Wi-Fi / Cloudflare Tunnel mode even before Firebase is configured.
  }

  final client = StoreClient();
  await AdService.init();
  await client.init(firebaseAvailable: firebaseOk);
  runApp(GhostMobileApp(client: client));
}

class GhostMobileApp extends StatelessWidget {
  final StoreClient client;
  const GhostMobileApp({super.key, required this.client});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Ghost Detection Pro',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(useMaterial3: true).copyWith(
        scaffoldBackgroundColor: const Color(0xFF070A12),
        colorScheme: const ColorScheme.dark(primary: Color(0xFF6366F1), secondary: Color(0xFF22C55E)),
      ),
      home: AnimatedBuilder(
        animation: client,
        builder: (ctx, _) => client.isPaired ? _HomeShell(client: client) : QrSetupScreen(client: client),
      ),
    );
  }
}

class _HomeShell extends StatefulWidget {
  final StoreClient client;
  const _HomeShell({super.key, required this.client});

  @override
  State<_HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<_HomeShell> {
  int _tab = 0;

  @override
  Widget build(BuildContext context) {
    final c = widget.client;
    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFF0B0F1A),
        title: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(c.storeName, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w800)),
            Text(
              c.connected
                  ? (c.activeBaseUrl == c.tunnelUrl && c.tunnelUrl.isNotEmpty ? 'Canlı Bağlı (Cloudflare 4G/5G)' : 'Canlı Bağlı (Mağaza Wi-Fi • 0 TL)')
                  : 'Bağlantı kontrol ediliyor…',
              style: TextStyle(fontSize: 11.5, color: c.connected ? const Color(0xFF22C55E) : const Color(0xFFF59E0B)),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'Mağaza Bağlantısını Değiştir',
            icon: const Icon(Icons.qr_code_2_rounded),
            onPressed: () async {
              final ok = await showDialog<bool>(
                context: context,
                builder: (d) => AlertDialog(
                  backgroundColor: const Color(0xFF101522),
                  title: const Text('Mağaza eşleştirmesini kaldır?'),
                  content: const Text('Yeni bir mağaza QR kodu okutmak için mevcut bağlantı silinecektir.'),
                  actions: [
                    TextButton(onPressed: () => Navigator.pop(d, false), child: const Text('İptal')),
                    ElevatedButton(onPressed: () => Navigator.pop(d, true), child: const Text('Kaldır')),
                  ],
                ),
              );
              if (ok == true) await c.unpair();
            },
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(child: _tab == 0 ? LiveFeedScreen(client: c) : CasesHistoryScreen(client: c)),
          GhostAdBanner(enabled: c.adsEnabled),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        backgroundColor: const Color(0xFF0B0F1A),
        selectedIndex: _tab,
        onDestinationSelected: (i) => setState(() => _tab = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.notifications_active_rounded), label: 'Canlı Alarmlar'),
          NavigationDestination(icon: Icon(Icons.folder_special_rounded), label: 'Vaka Geçmişi'),
        ],
      ),
    );
  }
}
