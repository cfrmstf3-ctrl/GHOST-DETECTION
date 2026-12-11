#define MyAppName "Ghost Detection Pro"
#define MyAppVersion "2.2.0"
#define MyAppPublisher "Ghost Detection Security"
#define MyServiceName "GhostDetectionService"

[Setup]
AppId={{8D4F6C21-9A2B-4E11-8B5E-77C0A12E9F01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
LicenseFile=..\LICENSE.txt
InfoAfterFile=..\KURULUM.txt
OutputDir=..\dist
OutputBaseFilename=GhostDetection_Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Dirs]
Name: "{commonappdata}\Ghost Detection"; Permissions: users-modify

[Files]
; Native Win32 Edge Service, Watchdog/Browser Launcher & Desktop Binaries (SSE2 x64 — runs on old PCs too)
Source: "..\ghost_detection_cpp\build\core_engine.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\ghost_detection_cpp\build\updater_service.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\ghost_detection_cpp\build\GhostDetection.exe"; DestDir: "{app}"; Flags: ignoreversion
; Optional zero-cost Cloudflare Tunnel binary (place cloudflared.exe next to installer before compiling to auto-bundle)
Source: "..\cloudflared.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\KURULUM.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

; Standalone Embedded CPython 3.12 Runtime (Zero system Python dependency)
Source: "..\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs

; Native C++17 AVX2 Core Runtime DLL (auto-falls back to SSE2 Python path on older CPUs)
Source: "..\ai_engine\ghost_native_core.dll"; DestDir: "{app}\ai_engine"; Flags: ignoreversion

; Local Management & Setup Web UI (http://localhost:8080/setup, /, /mobile)
Source: "..\ai_engine\web_ui\*"; DestDir: "{app}\ai_engine\web_ui"; Flags: ignoreversion recursesubdirs createallsubdirs

; Shipping Python AI Engine Modules ONLY
Source: "..\ai_engine\app_storage.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\body_intake_rule.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\camera_discovery.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\detector.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\server.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fast_backend.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fusion_engine.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\pipeline_utils.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\overlay_renderer.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\behavior_analyzer.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\skeleton_stgcn.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\skeleton_temporal.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\store_calibrator.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\system_setup.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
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
Source: "..\ai_engine\vlm_verifier.py"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\fusion_weights.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_head_meta.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\compression_report.json"; DestDir: "{app}\ai_engine"; Flags: ignoreversion

; Shipping Inference Models (OpenVINO IR + Dynamic ONNX for 320/160px + INT8 Temporal + ST-GCN + Multimodal Ensemble)
Source: "..\ai_engine\yolov8n-pose.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\yolov8n.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\shoplifting_model.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\skeleton_stgcn_action.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\temporal_action_model_int8_emb.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\ai_engine\temporal_action_model_int8.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_ensemble.joblib"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\models\*"; DestDir: "{app}\ai_engine\models"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\shoplifting_model_openvino_model\*"; DestDir: "{app}\ai_engine\shoplifting_model_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-seg_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-seg_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-pose_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-pose_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\updater_service.exe"; Parameters: "--open-panel"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\updater_service.exe"; Parameters: "--open-panel"; Tasks: desktopicon

[Run]
; 1) Register Windows Background Service (starts automatically even before user login)
Filename: "sc.exe"; Parameters: "stop {#MyServiceName}"; Flags: runhidden; StatusMsg: "Mevcut servis kontrol ediliyor..."
Filename: "sc.exe"; Parameters: "delete {#MyServiceName}"; Flags: runhidden
Filename: "sc.exe"; Parameters: "create {#MyServiceName} binPath= ""\""{app}\core_engine.exe\"""" start= auto DisplayName= ""Ghost Detection Pro AI Service"""; Flags: runhidden; StatusMsg: "Arka plan Windows servisi kaydediliyor..."
Filename: "sc.exe"; Parameters: "description {#MyServiceName} ""Ghost Detection Pro yerel yapay zeka magaza guvenlik servisi."""; Flags: runhidden
; 2) Configure automatic crash recovery (restart in 5 seconds)
Filename: "sc.exe"; Parameters: "failure {#MyServiceName} reset= 86400 actions= restart/5000/restart/5000/restart/15000"; Flags: runhidden
; 3) Allow LAN-only port 8080 through Windows Defender Firewall (store phones only, WAN blocked!)
Filename: "netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Ghost Detection Pro LAN (8080)"""; Flags: runhidden
Filename: "netsh.exe"; Parameters: "advfirewall firewall add rule name=""Ghost Detection Pro LAN (8080)"" dir=in action=allow protocol=TCP localport=8080 remoteip=LocalSubnet profile=private,domain"; Flags: runhidden; StatusMsg: "Yerel ag (LAN) guvenlik duvari kurali ekleniyor..."
; 4) Start service immediately
Filename: "sc.exe"; Parameters: "start {#MyServiceName}"; Flags: runhidden; StatusMsg: "Yapay zeka servisi baslatiliyor..."
; 5) Open 5-step browser Setup Wizard automatically at http://localhost:8080/setup
Filename: "{app}\updater_service.exe"; Parameters: "--open-setup"; Description: "Kurulum Sihirbazini Tarayicida Ac (http://localhost:8080/setup)"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "sc.exe"; Parameters: "stop {#MyServiceName}"; Flags: runhidden; RunOnceId: "StopGhostSvc"
Filename: "sc.exe"; Parameters: "delete {#MyServiceName}"; Flags: runhidden; RunOnceId: "DelGhostSvc"
Filename: "netsh.exe"; Parameters: "advfirewall firewall delete rule name=""Ghost Detection Pro LAN (8080)"""; Flags: runhidden; RunOnceId: "DelGhostFw"
