#define MyAppName "Ghost Detection Pro"
#define MyAppVersion "2.1.0"
#define MyAppPublisher "Ghost Detection Security"
#define MyAppExeName "GhostDetection.exe"

[Setup]
AppId={{8D4F6C21-9A2B-4E11-8B5E-77C0A12E9F01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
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
Name: "autostart"; Description: "Windows oturumu acilinca otomatik baslat (Gorev Zamanlayici)"; GroupDescription: "Baslangic Secenekleri:"; Flags: unchecked

[Dirs]
Name: "{commonappdata}\Ghost Detection"; Permissions: users-modify

[Files]
; Native Win32 C++17 Desktop Executable & Product Docs / Notices
Source: "..\ghost_detection_cpp\build\GhostDetection.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\KURULUM.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

; Standalone Embedded CPython 3.12 Runtime (No system Python, no ultralytics, no torch, no .venv)
Source: "..\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs

; Native C++17 AVX2 Core Runtime DLL
Source: "..\ai_engine\ghost_native_core.dll"; DestDir: "{app}\ai_engine"; Flags: ignoreversion

; Shipping Python AI Engine Modules ONLY (excludes training scripts, test_*.py, cvat_*.py, .venv, *.pt)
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

; Shipping Inference Models ONLY (OpenVINO IR + dynamic ONNX for 320/160px reshape; NO .pt files)
Source: "..\ai_engine\yolov8n-pose.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\yolov8n.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\shoplifting_model.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\temporal_action_model_int8_emb.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\skeleton_stgcn_action.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\student_distilled_action.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\yolov8n-pose_int8_calib.onnx"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\multimodal_ensemble.joblib"; DestDir: "{app}\ai_engine"; Flags: ignoreversion
Source: "..\ai_engine\models\*"; DestDir: "{app}\ai_engine\models"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\shoplifting_model_openvino_model\*"; DestDir: "{app}\ai_engine\shoplifting_model_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-seg_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-seg_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n-pose_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n-pose_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\ai_engine\yolov8n_openvino_model\*"; DestDir: "{app}\ai_engine\yolov8n_openvino_model"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "schtasks.exe"; Parameters: "/Create /F /SC ONLOGON /TN ""Ghost Detection Pro"" /TR ""\""{app}\{#MyAppExeName}\"""""; Flags: runhidden; Tasks: autostart
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "schtasks.exe"; Parameters: "/Delete /F /TN ""Ghost Detection Pro"""; Flags: runhidden; RunOnceId: "RemoveGhostAutoStart"
