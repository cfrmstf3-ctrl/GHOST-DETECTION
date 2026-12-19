import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mobile_ads/google_mobile_ads.dart';

/// Google AdMob banner service for free/trial store accounts.
/// Uses official Google test Ad Unit IDs unless overridden via `--dart-define=ADMOB_BANNER_ANDROID=...`.
class AdService {
  static bool _initialized = false;

  static const String _androidBannerOverride = String.fromEnvironment('ADMOB_BANNER_ANDROID', defaultValue: '');
  static const String _iosBannerOverride = String.fromEnvironment('ADMOB_BANNER_IOS', defaultValue: '');

  static String get bannerUnitId {
    if (Platform.isAndroid) {
      return _androidBannerOverride.isNotEmpty
          ? _androidBannerOverride
          : 'ca-app-pub-3940256099942544/6300978111';
    }
    if (Platform.isIOS) {
      return _iosBannerOverride.isNotEmpty
          ? _iosBannerOverride
          : 'ca-app-pub-3940256099942544/2934735716';
    }
    return '';
  }

  static Future<void> init() async {
    if (_initialized || kIsWeb) return;
    if (!Platform.isAndroid && !Platform.isIOS) return;
    try {
      await MobileAds.instance.initialize();
      _initialized = true;
    } catch (_) {
      // Never block alerts if AdMob fails to initialize offline.
    }
  }
}

class GhostAdBanner extends StatefulWidget {
  final bool enabled;
  const GhostAdBanner({super.key, required this.enabled});

  @override
  State<GhostAdBanner> createState() => _GhostAdBannerState();
}

class _GhostAdBannerState extends State<GhostAdBanner> {
  BannerAd? _banner;
  bool _loaded = false;

  @override
  void initState() {
    super.initState();
    if (widget.enabled) _load();
  }

  @override
  void didUpdateWidget(covariant GhostAdBanner oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.enabled && !oldWidget.enabled && _banner == null) {
      _load();
    } else if (!widget.enabled && _banner != null) {
      _banner?.dispose();
      _banner = null;
      _loaded = false;
    }
  }

  void _load() {
    if (kIsWeb || (!Platform.isAndroid && !Platform.isIOS)) return;
    final unitId = AdService.bannerUnitId;
    if (unitId.isEmpty) return;
    final ad = BannerAd(
      adUnitId: unitId,
      size: AdSize.banner,
      request: const AdRequest(),
      listener: BannerAdListener(
        onAdLoaded: (ad) {
          if (mounted) setState(() => _loaded = true);
        },
        onAdFailedToLoad: (ad, err) {
          ad.dispose();
          if (mounted) {
            setState(() {
              _banner = null;
              _loaded = false;
            });
          }
        },
      ),
    );
    ad.load();
    _banner = ad;
  }

  @override
  void dispose() {
    _banner?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.enabled || !_loaded || _banner == null) {
      return const SizedBox.shrink();
    }
    return Container(
      width: double.infinity,
      color: const Color(0xFF0B0F1A),
      alignment: Alignment.center,
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: SizedBox(
        width: _banner!.size.width.toDouble(),
        height: _banner!.size.height.toDouble(),
        child: AdWidget(ad: _banner!),
      ),
    );
  }
}
