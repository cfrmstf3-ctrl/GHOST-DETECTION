import 'package:firebase_core/firebase_core.dart' show FirebaseOptions;
import 'package:flutter/foundation.dart' show defaultTargetPlatform, kIsWeb, TargetPlatform;

/// Pre-configured Firebase options for project `ghost-detection-2413b` (GHOST DETECTION).
/// Not: Android / iOS derlemeden önce Firebase Console > Proje Ayarları > Uygulamalarınız bölümünden
/// `com.ghostdetection.mobile` için indirilen `google-services.json` ve `GoogleService-Info.plist`
/// dosyalarını `android/app/` ve `ios/Runner/` klasörlerine yerleştirin.
class DefaultFirebaseOptions {
  static FirebaseOptions get currentPlatform {
    if (kIsWeb) {
      return web;
    }
    switch (defaultTargetPlatform) {
      case TargetPlatform.android:
        return android;
      case TargetPlatform.iOS:
        return ios;
      default:
        return web;
    }
  }

  static const FirebaseOptions web = FirebaseOptions(
    apiKey: 'AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw',
    appId: '1:163181667243:web:1748b4ef2f748dfe4328ee',
    messagingSenderId: '163181667243',
    projectId: 'ghost-detection-2413b',
    authDomain: 'ghost-detection-2413b.firebaseapp.com',
    storageBucket: 'ghost-detection-2413b.firebasestorage.app',
    measurementId: 'G-5K0FJ4G4W1',
  );

  static const FirebaseOptions android = FirebaseOptions(
    apiKey: 'AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw',
    appId: '1:163181667243:android:1748b4ef2f748dfe4328ee',
    messagingSenderId: '163181667243',
    projectId: 'ghost-detection-2413b',
    storageBucket: 'ghost-detection-2413b.firebasestorage.app',
  );

  static const FirebaseOptions ios = FirebaseOptions(
    apiKey: 'AIzaSyAAd1m1ZbMaOfKq1jaYres4Nk0qSVXkwnw',
    appId: '1:163181667243:ios:1748b4ef2f748dfe4328ee',
    messagingSenderId: '163181667243',
    projectId: 'ghost-detection-2413b',
    storageBucket: 'ghost-detection-2413b.firebasestorage.app',
    iosBundleId: 'com.ghostdetection.mobile',
  );
}
