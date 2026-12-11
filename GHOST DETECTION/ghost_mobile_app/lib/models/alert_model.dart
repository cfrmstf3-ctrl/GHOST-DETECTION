class GhostAlert {
  final String id;
  final String caseId;
  final int caseAlertCount;
  final String cameraName;
  final String timestamp;
  final double confidence;
  final String reason;
  String status;
  String claimedBy;
  String claimedAt;
  String videoStatus;
  double videoDurationSec;
  bool keepEvidence;
  String falseAlarmReason;

  GhostAlert({
    required this.id,
    this.caseId = '',
    this.caseAlertCount = 1,
    required this.cameraName,
    required this.timestamp,
    required this.confidence,
    required this.reason,
    this.status = 'pending',
    this.claimedBy = '',
    this.claimedAt = '',
    this.videoStatus = 'recording',
    this.videoDurationSec = 0,
    this.keepEvidence = false,
    this.falseAlarmReason = '',
  });

  factory GhostAlert.fromJson(Map<String, dynamic> j) => GhostAlert(
        id: (j['id'] ?? '').toString(),
        caseId: (j['case_id'] ?? '').toString(),
        caseAlertCount: int.tryParse('${j['case_alert_count'] ?? 1}') ?? 1,
        cameraName: (j['camera_name'] ?? 'Kamera').toString(),
        timestamp: (j['timestamp'] ?? '').toString(),
        confidence: double.tryParse('${j['confidence'] ?? 0}') ?? 0.0,
        reason: (j['reason'] ?? 'Ürün bedene alındı. Çıkışta kontrol edin.').toString(),
        status: (j['status'] ?? 'pending').toString(),
        claimedBy: (j['claimed_by'] ?? '').toString(),
        claimedAt: (j['claimed_at'] ?? '').toString(),
        videoStatus: (j['video_status'] ?? 'recording').toString(),
        videoDurationSec: double.tryParse('${j['video_duration_sec'] ?? 0}') ?? 0.0,
        keepEvidence: j['keep_evidence'] == true,
        falseAlarmReason: (j['false_alarm_reason'] ?? '').toString(),
      );

  bool get isConfirmed => status == 'caught' || status == 'confirmed' || status == 'keep_evidence' || keepEvidence;
  bool get isClaimed => claimedBy.trim().isNotEmpty;
  bool get isVideoReady => videoStatus == 'ready';
}

const List<String> kFalseAlarmReasons = [
  'Müşteri kendi telefonunu/eşyasını koydu',
  'Ürünü rafa geri bıraktı',
  'Alışveriş sepetine/poşetine koydu',
  'Personel / kasiyer hareketi',
  'Diğer',
];
