import 'package:flutter/material.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

import '../services/store_client.dart';

/// Ekran 1: Tek Saniyelik QR Kurulum Ekranı
/// Kayıt yok, şifre yok, e-posta doğrulama yok — yalnızca büyük "Mağaza QR Kodunu Okut" butonu.
class QrSetupScreen extends StatefulWidget {
  final StoreClient client;
  const QrSetupScreen({super.key, required this.client});

  @override
  State<QrSetupScreen> createState() => _QrSetupScreenState();
}

class _QrSetupScreenState extends State<QrSetupScreen> {
  final _nameCtrl = TextEditingController();
  final _linkCtrl = TextEditingController();
  bool _scanning = false;
  bool _pairing = false;
  bool _googleBusy = false;
  bool _showManualLink = false;
  String? _error;

  Future<void> _handleGoogleSignIn() async {
    if (_googleBusy) return;
    setState(() {
      _googleBusy = true;
      _error = null;
    });
    final err = await widget.client.signInWithGoogle();
    if (mounted) {
      if (err == null && _nameCtrl.text.trim().isEmpty && widget.client.googleDisplayName.isNotEmpty) {
        _nameCtrl.text = widget.client.googleDisplayName;
      }
      setState(() {
        _googleBusy = false;
        _error = err;
      });
    }
  }

  Future<void> _handleQr(String code) async {
    if (_pairing) return;
    setState(() {
      _pairing = true;
      _scanning = false;
      _error = null;
    });
    final err = await widget.client.pairFromQr(code, customStaffName: _nameCtrl.text);
    if (mounted) {
      setState(() {
        _pairing = false;
        _error = err;
      });
    }
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    _linkCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_scanning) {
      return Scaffold(
        backgroundColor: Colors.black,
        appBar: AppBar(
          backgroundColor: Colors.black,
          title: const Text('Mağaza QR Kodunu Okut'),
          leading: IconButton(
            icon: const Icon(Icons.close),
            onPressed: () => setState(() => _scanning = false),
          ),
        ),
        body: Stack(
          children: [
            MobileScanner(
              onDetect: (cap) {
                for (final b in cap.barcodes) {
                  final raw = b.rawValue;
                  if (raw != null && raw.contains('pair=')) {
                    _handleQr(raw);
                    break;
                  }
                }
              },
            ),
            Center(
              child: Container(
                width: 240,
                height: 240,
                decoration: BoxDecoration(
                  border: Border.all(color: const Color(0xFF4BEB5F), width: 3),
                  borderRadius: BorderRadius.circular(18),
                ),
              ),
            ),
            const Positioned(
              bottom: 36,
              left: 24,
              right: 24,
              child: Text(
                'Mağaza bilgisayarındaki kurulum ekranında görünen QR kodu çerçevenin içine getirin.',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
              ),
            ),
          ],
        ),
      );
    }

    return Scaffold(
      backgroundColor: const Color(0xFF070A12),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(22),
                child: Image.asset('assets/logo.png', width: 92, height: 92, fit: BoxFit.cover),
              ),
              const SizedBox(height: 20),
              const Text(
                'Ghost Detection Pro',
                style: TextStyle(fontSize: 24, fontWeight: FontWeight.w800, color: Colors.white),
              ),
              const SizedBox(height: 6),
              const Text(
                'Aynı Wi-Fi şart değil — 4G/5G ile her yerden bağlanır.\nQR kodu okutun veya uzaktan bağlantı linkini yapıştırın.',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 13.5, color: Color(0xFF94A3B8)),
              ),
              const SizedBox(height: 28),
              TextField(
                controller: _nameCtrl,
                style: const TextStyle(color: Colors.white),
                decoration: InputDecoration(
                  labelText: 'Adınız / Göreviniz (İsteğe Bağlı)',
                  hintText: 'Örn: Ahmet • Kozmetik Reyonu',
                  hintStyle: const TextStyle(color: Color(0xFF5E6C84)),
                  labelStyle: const TextStyle(color: Color(0xFF94A3B8)),
                  filled: true,
                  fillColor: const Color(0xFF101522),
                  border: OutlineInputBorder(borderRadius: BorderRadius.circular(12), borderSide: const BorderSide(color: Color(0xFF2E3A52))),
                ),
              ),
              const SizedBox(height: 20),
              SizedBox(
                width: double.infinity,
                height: 52,
                child: OutlinedButton.icon(
                  onPressed: _googleBusy
                      ? null
                      : (widget.client.isGoogleSignedIn ? widget.client.signOutGoogle : _handleGoogleSignIn),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white,
                    side: BorderSide(
                      color: widget.client.isGoogleSignedIn ? const Color(0xFF22C55E) : const Color(0xFF334155),
                    ),
                    backgroundColor: const Color(0xFF101522),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  ),
                  icon: _googleBusy
                      ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2))
                      : Icon(
                          widget.client.isGoogleSignedIn ? Icons.verified_user_rounded : Icons.login_rounded,
                          color: widget.client.isGoogleSignedIn ? const Color(0xFF22C55E) : const Color(0xFF60A5FA),
                        ),
                  label: Text(
                    widget.client.isGoogleSignedIn
                        ? '${widget.client.googleDisplayName.isNotEmpty ? widget.client.googleDisplayName : widget.client.googleEmail} (Çıkış)'
                        : 'Google ile Giriş Yap',
                    style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w700),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              SizedBox(
                width: double.infinity,
                height: 60,
                child: ElevatedButton.icon(
                  onPressed: _pairing ? null : () => setState(() => _scanning = true),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: const Color(0xFF6366F1),
                    foregroundColor: Colors.white,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  ),
                  icon: _pairing
                      ? const SizedBox(width: 22, height: 22, child: CircularProgressIndicator(strokeWidth: 2.5, color: Colors.white))
                      : const Icon(Icons.qr_code_scanner_rounded, size: 28),
                  label: Text(
                    _pairing ? 'Mağazaya Bağlanılıyor…' : 'Mağaza QR Kodunu Okut',
                    style: const TextStyle(fontSize: 16.5, fontWeight: FontWeight.w700),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              TextButton.icon(
                onPressed: _pairing ? null : () => setState(() => _showManualLink = !_showManualLink),
                icon: const Icon(Icons.link_rounded, color: Color(0xFF38BDF8)),
                label: const Text(
                  'Farklı Ağdasınız? Uzaktan Link Yapıştır',
                  style: TextStyle(color: Color(0xFF38BDF8), fontWeight: FontWeight.w600),
                ),
              ),
              if (_showManualLink) ...[
                const SizedBox(height: 8),
                TextField(
                  controller: _linkCtrl,
                  onChanged: (_) => setState(() {}),
                  style: const TextStyle(color: Colors.white, fontSize: 13),
                  decoration: InputDecoration(
                    labelText: 'Mağaza Uzaktan Bağlantı Linki (https://...)',
                    hintText: 'PC panelinden kopyaladığınız linki yapıştırın',
                    hintStyle: const TextStyle(color: Color(0xFF5E6C84)),
                    labelStyle: const TextStyle(color: Color(0xFF94A3B8)),
                    filled: true,
                    fillColor: const Color(0xFF101522),
                    border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
                  ),
                ),
                const SizedBox(height: 10),
                SizedBox(
                  width: double.infinity,
                  height: 48,
                  child: OutlinedButton.icon(
                    onPressed: _pairing || _linkCtrl.text.trim().isEmpty
                        ? () {
                            if (_linkCtrl.text.trim().isNotEmpty) _handleQr(_linkCtrl.text.trim());
                          }
                        : () => _handleQr(_linkCtrl.text.trim()),
                    icon: const Icon(Icons.public_rounded),
                    label: const Text('Uzaktan Bağlan (4G/5G)'),
                  ),
                ),
              ],
              if (_error != null) ...[
                const SizedBox(height: 16),
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: const Color(0x33EF4444),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: const Color(0xFFEF4444)),
                  ),
                  child: Text(_error!, style: const TextStyle(color: Color(0xFFFCA5A5), fontSize: 13)),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
