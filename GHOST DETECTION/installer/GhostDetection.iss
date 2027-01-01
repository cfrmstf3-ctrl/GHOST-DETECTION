#define MyAppName "Ghost Detection Pro"
#define MyAppVersion "2.7.0"
#define MyAppPublisher "Ghost Detection Security"
#define MyServiceName "GhostDetectionService"
; Microsoft's C++ runtime (put here by scripts\build_release.ps1), see NeedsRuntime
#define RuntimeVersion GetVersionNumbersString(AddBackslash(SourcePath) + "..\vc_redist.x64.exe")

[Setup]
AppId={{8D4F6C21-9A2B-4E11-8B5E-77C0A12E9F01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL=https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/
AppSupportURL=https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/
AppUpdatesURL=https://cfrmstf3-ctrl.github.io/GHOST-DETECTION/
VersionInfoVersion=2.7.0.0
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription={#MyAppName} Kurulum Paketi
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
LicenseFile=..\LICENSE.txt
InfoAfterFile=..\KURULUM.txt
OutputDir=..\dist
OutputBaseFilename=GhostDetection_Setup
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
SetupIconFile=..\assets\ghost_logo.ico
CloseApplications=force
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#ifdef EnableSignTool
SignTool=ghostsign
SignedUninstaller=yes
#endif

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
turkish.DeleteRecords=Kamera kayıtları, uyarılar ve ayarlar bu bilgisayarda duruyor:%n%1%n%nOnlar da silinsin mi? Silinen kayıtlar geri getirilemez.%n%nProgramı yeniden kuracaksanız ya da delil olarak saklamanız gereken bir kayıt varsa Hayır'ı seçin.
english.DeleteRecords=Recordings, alerts and settings are still on this computer:%n%1%n%nDelete them as well? This cannot be undone.%n%nChoose No if you are going to install the program again or have to keep a recording as evidence.
turkish.RecordsLeft=Kayıtların bir kısmı silinemedi. Bilgisayarı yeniden başlatıp bu klasörü elle silin:%n%1
english.RecordsLeft=Some of the recordings could not be deleted. Restart the computer and delete this folder yourself:%n%1

turkish.RuntimeMissing=Programın gerek duyduğu Microsoft Visual C++ bileşeni kurulamadı. Program bu yüzden açılmayabilir.%n%nBilgisayarı yeniden başlatın ve bu kurulumu bir kez daha çalıştırın.
english.RuntimeMissing=A Microsoft Visual C++ component that the program needs could not be installed. The program may therefore not open.%n%nRestart the computer and run this setup once more.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Dirs]
; Records, settings and backups: the service closes this folder to ordinary Windows users at every start (close_data_root in app_storage.py)
Name: "{commonappdata}\Ghost Detection"

[Files]
; Microsoft's C++ runtime: unpacked and run only where it is missing or older
Source: "..\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall nocompression; Check: NeedsRuntime
; Native Win32 Edge Service and Watchdog/Browser Launcher (SSE2 x64 — runs on old PCs too)
Source: "..\ghost_detection_cpp\build\core_engine.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\ghost_detection_cpp\build\updater_service.exe"; DestDir: "{app}"; Flags: ignoreversion
; Optional zero-cost Cloudflare Tunnel binary (place cloudflared.exe next to installer before compiling to auto-bundle)
Source: "..\cloudflared.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\assets\ghost_logo.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\assets\ghost_logo.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion
Source: "..\KURULUM.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
; Notices and forms the shop needs for law 6698 (KVKK), opened from the panel and the wizard (server.py, /belgeler)
Source: "..\docs\*.html"; DestDir: "{app}\docs"; Flags: ignoreversion

; Standalone Embedded CPython 3.12 Runtime (Zero system Python dependency)
Source: "..\runtime\*"; DestDir: "{app}\runtime"; Excludes: "*.whl"; Flags: ignoreversion recursesubdirs createallsubdirs

; Native C++17 AVX2 Core Runtime DLL (auto-falls back to SSE2 Python path on older CPUs)
Source: "..\ai_engine\ghost_native_core.dll"; DestDir: "{app}\ai_engine"; Flags: ignoreversion

; Local Management & Setup Web UI (http://localhost:8080/setup, /, /mobile)
Source: "..\ai_engine\web_ui\*"; DestDir: "{app}\ai_engine\web_ui"; Flags: ignoreversion recursesubdirs createallsubdirs

; Shipping Python AI Engine Modules ONLY
Source: "..\VERSION"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\ai_engine\version.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\app_storage.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\auth_rbac.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\license_manager.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\vendor_signing.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\camera_autoconnect.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\zone_zoom.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\zone_rules.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\safety_monitor.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\exit_trajectory.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\backup_restore.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\update_manager.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\health_monitor.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\calibration_advisor.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\video_lab.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fleet_manager.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\camera_adapter.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector_models.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\alert_decision.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\evidence_pipeline.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\server_state.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\routers\*.py"; DestDir: "{app}\ai_engine\routers"; Flags: ignoreversion
Source: "..\ai_engine\body_intake_rule.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\own_item_shield.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pose_track_manager.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\camera_discovery.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector_inference.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector_custom_mode.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector_pose_pipeline.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector_alerts.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\server.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fast_backend.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\gpu_twin.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\hand_item.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\hand_state.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\last_look.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\hub_link.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\camera_trial.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\clip_ai.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\vlm_verifier.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multi_thief.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\distant_cctv.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detection_boosters.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\object_tracker.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\retail_advanced.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\enterprise_scale.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fleet_worker.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\store_watchdog.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pilot_store_features.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pilot_finetune.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pos_integration.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\alert_channels.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fusion_engine.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pipeline_utils.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\overlay_renderer.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\behavior_analyzer.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\skeleton_stgcn.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\skeleton_temporal.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\store_calibrator.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\system_setup.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\telegram_bot.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\incident_manager.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\mobile_bridge.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\ops_scheduler.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\smart_analytics.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\garment_parser.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\decision_engine.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\active_learning.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_head.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\temporal_verifier.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\alert_store.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\native_accel.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\zero_copy_bus.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\ops_runtime.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fusion_weights.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_head_meta.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\compression_report.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion

; Optional offline local MiniCPM-V clip AI (~1.3 GB). Disabled by default so the setup EXE stays lean (~470 MB)
; and opens instantaneously on Windows without Defender scanning 1.7 GB (Cloud 2-Stage Gemini VLM handles verification).
; Pass /DBundleClipAI to ISCC.exe to bundle offline GGUF weights, and /F<name> so that it does not replace the lean one.
#ifdef BundleClipAI
Source: "..\clip_ai\*"; DestDir: "{app}\clip_ai"; Excludes: "*.gguf"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\clip_ai\*.gguf"; DestDir: "{app}\clip_ai"; Flags: ignoreversion nocompression skipifsourcedoesntexist
#endif

; Shipping Inference Models (YOLO26 End-to-End OpenVINO/ONNX + 50-epoch Shoplifting + INT8 Temporal + ST-GCN + Multimodal Ensemble)
Source: "..\ai_engine\yolo26n.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\yolov8n-pose.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\yolov8n.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\shoplifting_model.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\skeleton_stgcn_action.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\temporal_action_model_int8_emb.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\temporal_action_model_int8.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\temporal_action_model_v3_int8.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_ensemble.joblib"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_ensemble.npz"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\hand_look.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\models\*"; DestDir: "{app}\ai_engine\models"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolo26n-pose_int8_openvino_model\*"; DestDir: "{app}\ai_engine\yolo26n-pose_int8_openvino_model"; Flags: ignoreversion skipifsourcedoesntexist recursesubdirs createallsubdirs
Source: "..\ai_engine\shoplifting_model_int8_openvino_model\*"; DestDir: "{app}\ai_engine\shoplifting_model_int8_openvino_model"; Flags: ignoreversion skipifsourcedoesntexist recursesubdirs createallsubdirs
Source: "..\ai_engine\yolo26n-pose_openvino_model\*"; DestDir: "{app}\ai_engine\yolo26n-pose_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\shoplifting_model_openvino_model\*"; DestDir: "{app}\ai_engine\shoplifting_model_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-seg_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-seg_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-pose_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-pose_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\updater_service.exe"; Parameters: "--open-panel"; IconFilename: "{app}\ghost_logo.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\updater_service.exe"; Parameters: "--open-panel"; IconFilename: "{app}\ghost_logo.ico"; Tasks: desktopicon

[Run]
; 0) Microsoft's C++ runtime comes first: without it the service cannot start
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; Check: NeedsRuntime; AfterInstall: TellIfRuntimeIsMissing; StatusMsg: "Microsoft Visual C++ bileseni kuruluyor..."
; 1) Register Windows Background Service (starts automatically even before user login)
Filename: "sc.exe"; Parameters: "stop {#MyServiceName}"; Flags: runhidden; StatusMsg: "Mevcut servis kontrol ediliyor..."
Filename: "sc.exe"; Parameters: "delete {#MyServiceName}"; Flags: runhidden
Filename: "sc.exe"; Parameters: "create {#MyServiceName} binPath= ""\""{app}\core_engine.exe\"""" start= auto DisplayName= ""Ghost Detection Pro AI Service"""; Flags: runhidden; StatusMsg: "Arka plan Windows servisi kaydediliyor..."
Filename: "sc.exe"; Parameters: "description {#MyServiceName} ""Ghost Detection Pro yerel yapay zeka magaza guvenlik servisi."""; Flags: runhidden
; Signed-in users may start the service (RP for IU; the rest are the defaults of Windows): the desktop icon opens the program
; again after "Programi kapat". Stopping it stays with administrators and the program itself.
Filename: "sc.exe"; Parameters: "sdset {#MyServiceName} D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)(A;;CCLCSWRPLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)"; Flags: runhidden
; 2) Configure automatic crash recovery (restart in 5 seconds)
Filename: "sc.exe"; Parameters: "failure {#MyServiceName} reset= 86400 actions= restart/5000/restart/5000/restart/15000"; Flags: runhidden
; 3) Allow LAN-only port 8080 through Windows Defender Firewall (store phones only, WAN blocked!)
Filename: "netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Ghost Detection Pro LAN (8080)"""; Flags: runhidden
Filename: "netsh.exe"; Parameters: "advfirewall firewall add rule name=""Ghost Detection Pro LAN (8080)"" dir=in action=allow protocol=TCP localport=8080 remoteip=LocalSubnet profile=private,domain"; Flags: runhidden; StatusMsg: "Yerel ag (LAN) guvenlik duvari kurali ekleniyor..."
; 4) Start service immediately
Filename: "sc.exe"; Parameters: "start {#MyServiceName}"; Flags: runhidden; StatusMsg: "Yapay zeka servisi baslatiliyor..."
; 5) Open the program: it shows the Setup Wizard by itself until the setup was completed once
Filename: "{app}\updater_service.exe"; Parameters: "--open-panel"; Description: "Ghost Detection Pro uygulamasini ac"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "sc.exe"; Parameters: "stop {#MyServiceName}"; Flags: runhidden; RunOnceId: "StopGhostSvc"
Filename: "sc.exe"; Parameters: "delete {#MyServiceName}"; Flags: runhidden; RunOnceId: "DelGhostSvc"
Filename: "netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Ghost Detection Pro LAN (8080)"""; Flags: runhidden; RunOnceId: "DelGhostFw"

[Code]
function RuntimeFileIsOld(const Name: String): Boolean;
var
  Here, Ours: Int64;
begin
  StrToVersion('{#RuntimeVersion}', Ours);
  Result := not GetPackedVersion(ExpandConstant('{sys}\') + Name, Here) or (ComparePackedVersion(Here, Ours) < 0);
end;

{ Our programs, the parts of Python and the AI for the clips do not start without Microsoft's C++ runtime, and a new Windows does
  not have it. True if a file of it is missing here or older than the one we bring. }
function NeedsRuntime(): Boolean;
begin
  Result := RuntimeFileIsOld('msvcp140.dll') or RuntimeFileIsOld('msvcp140_1.dll') or
    RuntimeFileIsOld('vcruntime140.dll') or RuntimeFileIsOld('vcruntime140_1.dll');
end;

procedure TellIfRuntimeIsMissing();
begin
  if NeedsRuntime() and not WizardSilent() then
    MsgBox(CustomMessage('RuntimeMissing'), mbError, MB_OK);
end;

procedure StopGhostProcessesAndService();
var
  ResultCode: Integer;
  SysDir: String;
  AppDir: String;
  PsFile: String;
  PsScript: String;
begin
  SysDir := ExpandConstant('{sys}');
  AppDir := ExpandConstant('{app}');

  { 1) Disable service start & auto-recovery BEFORE stopping so SCM never respawns core_engine.exe }
  Exec(SysDir + '\sc.exe', 'config {#MyServiceName} start= disabled', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\sc.exe', 'failureflag {#MyServiceName} 0', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\sc.exe', 'failure {#MyServiceName} reset= 86400 actions= ""', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  { 2) Synchronously stop service }
  Exec(SysDir + '\net.exe', 'stop {#MyServiceName} /y', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\sc.exe', 'stop {#MyServiceName}', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  { 3) Kill UI/watchdogs FIRST so nothing respawns core_engine.exe, then kill engine, clip AI & tunnel trees }
  Exec(SysDir + '\taskkill.exe', '/F /T /IM GhostDetection.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\taskkill.exe', '/F /T /IM updater_service.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\taskkill.exe', '/F /T /IM core_engine.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\taskkill.exe', '/F /T /IM cloudflared.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Exec(SysDir + '\taskkill.exe', '/F /T /IM llama-server.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  { 4) Remove old service registration }
  Exec(SysDir + '\sc.exe', 'delete {#MyServiceName}', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  { 5) Write & run bulletproof cleanup script covering current + legacy install folders and Code-5 rename fallback }
  PsFile := ExpandConstant('{tmp}\stop_ghost_upgrade.ps1');
  PsScript :=
    '$ErrorActionPreference = ''SilentlyContinue''' + #13#10 +
    '$appDir = ''' + AppDir + '''' + #13#10 +
    '$pf = [Environment]::GetFolderPath(''ProgramFiles'')' + #13#10 +
    '$dirs = @($appDir, (Join-Path $pf ''Ghost Detection''), (Join-Path $pf ''Ghost Detection Pro'')) | Where-Object { $_ } | Select-Object -Unique' + #13#10 +
    '$targets = @(''core_engine.exe'', ''updater_service.exe'', ''GhostDetection.exe'', ''ghost_native_core.dll'')' + #13#10 +
    'for ($i = 0; $i -lt 20; $i++) {' + #13#10 +
    '  Get-Process -Name core_engine,updater_service,GhostDetection,cloudflared,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue' + #13#10 +
    '  $procs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {' + #13#10 +
    '    $p = $_; if ($p.ProcessId -eq $PID) { return $false }' + #13#10 +
    '    foreach ($d in $dirs) {' + #13#10 +
    '      if ($p.ExecutablePath -and $p.ExecutablePath.StartsWith($d, [System.StringComparison]::OrdinalIgnoreCase)) { return $true }' + #13#10 +
    '      if ($p.CommandLine -and $p.CommandLine.IndexOf($d, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }' + #13#10 +
    '    }' + #13#10 +
    '    return $false' + #13#10 +
    '  })' + #13#10 +
    '  foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }' + #13#10 +
    '  $alive = @(Get-Process -Name core_engine,updater_service,GhostDetection,cloudflared,llama-server -ErrorAction SilentlyContinue)' + #13#10 +
    '  if ($alive.Count -eq 0 -and $procs.Count -eq 0) {' + #13#10 +
    '    $allFree = $true' + #13#10 +
    '    foreach ($t in $targets) {' + #13#10 +
    '      $fp = Join-Path $appDir $t' + #13#10 +
    '      if (-not (Test-Path $fp)) { $fp = Join-Path (Join-Path $appDir ''ai_engine'') $t }' + #13#10 +
    '      if (Test-Path $fp) {' + #13#10 +
    '        try { attrib -R -S -H $fp 2>$null; Remove-Item -LiteralPath $fp -Force -ErrorAction Stop } catch { $allFree = $false }' + #13#10 +
    '      }' + #13#10 +
    '    }' + #13#10 +
    '    if ($allFree) { break }' + #13#10 +
    '  }' + #13#10 +
    '  Start-Sleep -Milliseconds 250' + #13#10 +
    '}' + #13#10 +
    '$locked = @($targets | ForEach-Object { $p1 = Join-Path $appDir $_; $p2 = Join-Path (Join-Path $appDir ''ai_engine'') $_; if (Test-Path $p1) { $p1 } elseif (Test-Path $p2) { $p2 } })' + #13#10 +
    'if ($locked.Count -gt 0) {' + #13#10 +
    '  Add-Type -TypeDefinition ''using System; using System.Runtime.InteropServices; public static class GhostWin32 { [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] public static extern bool MoveFileEx(string lpExistingFileName, string lpNewFileName, int dwFlags); }'' -ErrorAction SilentlyContinue' + #13#10 +
    '  $stamp = [DateTime]::UtcNow.ToString(''yyyyMMddHHmmss'')' + #13#10 +
    '  foreach ($fp in $locked) {' + #13#10 +
    '    try { Remove-Item -LiteralPath $fp -Force -ErrorAction Stop } catch {' + #13#10 +
    '      $bak = $fp + ''.old.'' + $stamp' + #13#10 +
    '      try {' + #13#10 +
    '        Rename-Item -LiteralPath $fp -NewName (Split-Path $bak -Leaf) -Force -ErrorAction Stop' + #13#10 +
    '        [GhostWin32]::MoveFileEx($bak, $null, 4) | Out-Null' + #13#10 +
    '      } catch {}' + #13#10 +
    '    }' + #13#10 +
    '  }' + #13#10 +
    '}' + #13#10 +
    'Get-ChildItem -Path $appDir -Filter ''*.old.*'' -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue' + #13#10 +
    'Remove-Item -LiteralPath (Join-Path ([Environment]::GetFolderPath(''CommonApplicationData'')) ''Ghost Detection\logs\ekran_karti.json'') -Force -ErrorAction SilentlyContinue' + #13#10;
  SaveStringToFile(PsFile, PsScript, False);
  Exec(SysDir + '\WindowsPowerShell\v1.0\powershell.exe', '-NoProfile -ExecutionPolicy Bypass -File "' + PsFile + '"', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  DeleteFile(PsFile);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  StopGhostProcessesAndService();
end;

{ The recordings show people, so the shop decides about them: they are neither left behind without a word nor deleted without a yes. }
procedure OfferToDeleteRecords();
var
  Folder: String;
begin
  Folder := ExpandConstant('{commonappdata}\Ghost Detection');
  if DirExists(Folder) and (MsgBox(FmtMessage(CustomMessage('DeleteRecords'), [Folder]), mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES) then
    if not DelTree(Folder, True, True, True) then
      MsgBox(FmtMessage(CustomMessage('RecordsLeft'), [Folder]), mbError, MB_OK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    StopGhostProcessesAndService();
  end;
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
    OfferToDeleteRecords();
end;
