import 'package:firebase_core/firebase_core.dart' show FirebaseOptions;
import 'package:flutter/foundation.dart' show defaultTargetPlatform, kIsWeb, TargetPlatform;

/// Pre-configured Firebase options for project `ghost-detection-d7425` (GHOST DETECTION).
class DefaultFirebaseOptions {
  static FirebaseOptions get currentPlatform {
    if (kIsWeb) {
      throw UnsupportedError('Web platform uses the store PC local /mobile PWA.');
    }
    switch (defaultTargetPlatform) {
      case TargetPlatform.android:
        return android;
      case TargetPlatform.iOS:
        return ios;
      default:
        throw UnsupportedError('DefaultFirebaseOptions are configured for Android and iOS.');
    }
  }

  static const FirebaseOptions android = FirebaseOptions(
    apiKey: 'AIzaSyDbfJgbfLcW7EHnej5__qddvkbmeip8L94',
    appId: '1:11920218017:android:d4fe2f946f1180f2ebdde0',
    messagingSenderId: '11920218017',
    projectId: 'ghost-detection-d7425',
    databaseURL: 'https://ghost-detection-d7425-default-rtdb.europe-west1.firebasedatabase.app',
    storageBucket: 'ghost-detection-d7425.firebasestorage.app',
  );

  static const FirebaseOptions ios = FirebaseOptions(
    apiKey: 'AIzaSyACBI3gCxJ0zscTcIpHiGks9TFszOCIThw',
    appId: '1:11920218017:ios:8ef39fad1cd4acbbebdde0',
    messagingSenderId: '11920218017',
    projectId: 'ghost-detection-d7425',
    databaseURL: 'https://ghost-detection-d7425-default-rtdb.europe-west1.firebasedatabase.app',
    storageBucket: 'ghost-detection-d7425.firebasestorage.app',
    iosBundleId: 'com.ghostdetection.mobile',
  );
}
