; Inno Setup installer for Kafila
;
; Build it with the build script, from the top of the source tree:
;
; powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 app ollama installer
;
; Kafila installs beside Ollama without touching it: its own install and data
; directories, executable names, URL scheme and AppId.

#define MyAppName "Kafila"
#if GetEnv("PKG_VERSION") != ""
  #define MyAppVersion GetEnv("PKG_VERSION")
#else
  #define MyAppVersion "0.0.0"
#endif
#define MyAppPublisher "Kafila"
#define MyAppURL "https://kafila.co/"
#define MyAppExeName "Kafila App.exe"
#define MyServerExeName "kafila.exe"
#define MyIcon ".\assets\app.ico"

[Setup]
; AppId identifies Kafila to Windows across upgrades. Never reuse it, and never
; change it: a new one installs a second copy instead of upgrading.
AppId={{DCD2E3CF-FAF3-4572-9C6A-987AE2B1ECAD}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
ArchitecturesAllowed=x64compatible arm64
ArchitecturesInstallIn64BitMode=x64compatible arm64
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputBaseFilename="KafilaSetup"
SetupIconFile={#MyIcon}
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/ultra64
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=8
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
OutputDir=..\dist\

; Filename will be %TEMP%\Setup Log*.txt
SetupLogging=yes
CloseApplications=no
RestartApplications=no
RestartIfNeededByRun=no

; https://jrsoftware.org/ishelp/index.php?topic=setup_wizardimagefile
WizardSmallImageFile=.\assets\setup.bmp

; Windows 10 22H2 or newer renders the UI's text correctly.
MinVersion=10.0.10240

; quiet...
DisableDirPage=yes
DisableFinishedPage=yes
DisableReadyMemo=yes
DisableReadyPage=yes
DisableStartupPrompt=yes

#if GetEnv("KEY_CONTAINER")
SignTool=MySignTool
SignedUninstaller=yes
#endif

SetupMutex=KafilaSetupMutex

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[LangOptions]
DialogFontSize=12

[Files]
; The model server is built as ollama.exe and installed as kafila.exe, so that
; it never shares a process name with an Ollama install. Its runtime, MLX's
; CUDA libraries included, sits in lib\ollama beside it, where it looks.
#if FileExists("..\dist\windows-kafila-app-amd64.exe")
Source: "..\dist\windows-kafila-app-amd64.exe"; DestDir: "{app}"; DestName: "{#MyAppExeName}"; Check: not IsArm64(); Flags: ignoreversion 64bit; BeforeInstall: TaskKill('{#MyAppExeName}')
Source: "..\dist\windows-amd64\ollama.exe"; DestDir: "{app}"; DestName: "{#MyServerExeName}"; Check: not IsArm64(); Flags: ignoreversion 64bit; BeforeInstall: TaskKill('{#MyServerExeName}')
Source: "..\dist\windows-amd64\lib\ollama\*"; DestDir: "{app}\lib\ollama\"; Check: not IsArm64(); Flags: ignoreversion 64bit recursesubdirs
#endif

; For local development, rely on binary compatibility at runtime since we can't cross compile
#if FileExists("..\dist\windows-kafila-app-arm64.exe")
Source: "..\dist\windows-kafila-app-arm64.exe"; DestDir: "{app}"; DestName: "{#MyAppExeName}"; Check: IsArm64(); Flags: ignoreversion 64bit; BeforeInstall: TaskKill('{#MyAppExeName}')
#else
Source: "..\dist\windows-kafila-app-amd64.exe"; DestDir: "{app}"; DestName: "{#MyAppExeName}"; Check: IsArm64(); Flags: ignoreversion 64bit; BeforeInstall: TaskKill('{#MyAppExeName}')
#endif

#if FileExists("..\dist\windows-arm64\ollama.exe")
Source: "..\dist\windows-arm64\ollama.exe"; DestDir: "{app}"; DestName: "{#MyServerExeName}"; Check: IsArm64(); Flags: ignoreversion 64bit; BeforeInstall: TaskKill('{#MyServerExeName}')
#endif
#if DirExists("..\dist\windows-arm64\lib\ollama")
Source: "..\dist\windows-arm64\lib\ollama\*"; DestDir: "{app}\lib\ollama\"; Check: IsArm64(); Flags: ignoreversion 64bit recursesubdirs
#endif

Source: ".\assets\app.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\app.ico"
Name: "{userprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\app.ico"

[InstallDelete]
; A clean runtime on every upgrade, so libraries a release dropped don't linger.
Type: filesandordirs; Name: "{app}\lib\ollama"

[Run]
Filename: "{cmd}"; Parameters: "/C set PATH={app};%PATH% & ""{app}\{#MyAppExeName}"""; Flags: postinstall nowait runhidden

[UninstallRun]
; /t takes the model server's children with it. Nothing is killed by a name
; another program could share, such as llama-server.exe.
Filename: "taskkill"; Parameters: "/im ""{#MyAppExeName}"" /f /t"; Flags: runhidden; RunOnceId: "KillApp"
Filename: "taskkill"; Parameters: "/im ""{#MyServerExeName}"" /f /t"; Flags: runhidden; RunOnceId: "KillServer"
; Give the processes time to exit and release their files.
Filename: "{cmd}"; Parameters: "/c timeout 5"; Flags: runhidden; RunOnceId: "WaitForExit"

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
Type: files; Name: "{userstartup}\{#MyAppName}.lnk"
; The data directory is cleared in CurUninstallStepChanged, which keeps the
; downloaded models unless the user asks for them to go too.

[Messages]
WizardReady=Kafila
ReadyLabel1=%nRun one model across several machines.
SetupAppRunningError=Another Kafila installer is running.%n%nPlease cancel or finish the other installer, then click OK to continue with this install, or Cancel to exit.

[Registry]
Root: HKCU; Subkey: "Environment"; \
    ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; \
    Check: NeedsAddPath('{app}')
; Session links: kafila://join/<code>
Root: HKCU; Subkey: "Software\Classes\kafila"; ValueType: string; ValueName: ""; ValueData: "URL:Kafila Protocol"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\kafila"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\kafila\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"",0"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\kafila\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" ""%1"""; Flags: uninsdeletekey

[Code]

function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER,
    'Environment',
    'Path', OrigPath)
  then begin
    Result := True;
    exit;
  end;
  { look for the path with leading and trailing semicolon }
  { Pos() returns 0 if not found }
  Result := Pos(';' + ExpandConstant(Param) + ';', ';' + OrigPath + ';') = 0;
end;

{ RemovePath takes the install directory back out of the user's Path. }
procedure RemovePath(Dir: string);
var
  OrigPath: string;
  P: Integer;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
    exit;
  OrigPath := ';' + OrigPath + ';';
  P := Pos(';' + Dir + ';', OrigPath);
  if P = 0 then
    exit;
  Delete(OrigPath, P, Length(Dir) + 1);
  OrigPath := Copy(OrigPath, 2, Length(OrigPath) - 2);
  RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath);
end;

function GetDirSize(Path: String): Int64;
var
  FindRec: TFindRec;
  FilePath: string;
  Size: Int64;
begin
  if FindFirst(Path + '\*', FindRec) then begin
    Result := 0;
    try
      repeat
        if (FindRec.Name <> '.') and (FindRec.Name <> '..') then begin
          FilePath := Path + '\' + FindRec.Name;
          if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then begin
            Size := GetDirSize(FilePath);
          end else begin
            Size := Int64(FindRec.SizeHigh) shl 32 + FindRec.SizeLow;
          end;
          Result := Result + Size;
        end;
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end else begin
    Log(Format('Failed to list %s', [Path]));
    Result := -1;
  end;
end;

{ DelTreeExcept empties Dir of everything but the entry named Keep. }
procedure DelTreeExcept(Dir: string; Keep: string);
var
  FindRec: TFindRec;
  Entry: string;
begin
  if not FindFirst(Dir + '\*', FindRec) then
    exit;
  try
    repeat
      if (FindRec.Name <> '.') and (FindRec.Name <> '..') and (CompareText(FindRec.Name, Keep) <> 0) then begin
        Entry := Dir + '\' + FindRec.Name;
        if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then
          DelTree(Entry, True, True, True)
        else
          DeleteFile(Entry);
      end;
    until not FindNext(FindRec);
  finally
    FindClose(FindRec);
  end;
end;

var
  DeleteModelsChecked: Boolean;

function DataDir(): string;
begin
  Result := ExpandConstant('{localappdata}\{#MyAppName}');
end;

function ModelsDir(): string;
begin
  Result := DataDir() + '\models';
end;

procedure InitializeUninstallProgressForm();
var
  UninstallPage: TNewNotebookPage;
  UninstallButton: TNewButton;
  DeleteModelsCheckbox: TNewCheckBox;
  OriginalPageNameLabel: string;
  OriginalPageDescriptionLabel: string;
  OriginalCancelButtonEnabled: Boolean;
  OriginalCancelButtonModalResult: Integer;
  ctrl: TWinControl;
  ModelsSize: Int64;
begin
  if UninstallSilent or not DirExists(ModelsDir()) then
    exit;

  ctrl := UninstallProgressForm.CancelButton;
  UninstallButton := TNewButton.Create(UninstallProgressForm);
  UninstallButton.Parent := UninstallProgressForm;
  UninstallButton.Left := ctrl.Left - ctrl.Width - ScaleX(10);
  UninstallButton.Top := ctrl.Top;
  UninstallButton.Width := ctrl.Width;
  UninstallButton.Height := ctrl.Height;
  UninstallButton.TabOrder := ctrl.TabOrder;
  UninstallButton.Caption := 'Uninstall';
  UninstallButton.ModalResult := mrOK;
  UninstallProgressForm.CancelButton.TabOrder := UninstallButton.TabOrder + 1;
  UninstallPage := TNewNotebookPage.Create(UninstallProgressForm);
  UninstallPage.Notebook := UninstallProgressForm.InnerNotebook;
  UninstallPage.Parent := UninstallProgressForm.InnerNotebook;
  UninstallPage.Align := alClient;
  UninstallProgressForm.InnerNotebook.ActivePage := UninstallPage;

  ctrl := UninstallProgressForm.StatusLabel;
  with TNewStaticText.Create(UninstallProgressForm) do begin
    Parent := UninstallPage;
    Top := ctrl.Top;
    Left := ctrl.Left;
    Width := ctrl.Width;
    Height := ctrl.Height;
    AutoSize := False;
    ShowAccelChar := False;
    Caption := '';
  end;

  ModelsSize := GetDirSize(ModelsDir());

  { Models take hours to download again, so they stay unless the user says. }
  DeleteModelsCheckbox := TNewCheckBox.Create(UninstallProgressForm);
  DeleteModelsCheckbox.Parent := UninstallPage;
  DeleteModelsCheckbox.Top := ctrl.Top + ScaleY(30);
  DeleteModelsCheckbox.Left := ctrl.Left;
  DeleteModelsCheckbox.Width := ScaleX(300);
  if ModelsSize > 1024*1024*1024 then begin
    DeleteModelsCheckbox.Caption := 'Remove models (' + IntToStr(ModelsSize/(1024*1024*1024)) + ' GB) ' + ModelsDir();
  end else if ModelsSize > 1024*1024 then begin
    DeleteModelsCheckbox.Caption := 'Remove models (' + IntToStr(ModelsSize/(1024*1024)) + ' MB) ' + ModelsDir();
  end else begin
    DeleteModelsCheckbox.Caption := 'Remove models ' + ModelsDir();
  end;
  DeleteModelsCheckbox.Checked := False;

  OriginalPageNameLabel := UninstallProgressForm.PageNameLabel.Caption;
  OriginalPageDescriptionLabel := UninstallProgressForm.PageDescriptionLabel.Caption;
  OriginalCancelButtonEnabled := UninstallProgressForm.CancelButton.Enabled;
  OriginalCancelButtonModalResult := UninstallProgressForm.CancelButton.ModalResult;

  UninstallProgressForm.PageNameLabel.Caption := '';
  UninstallProgressForm.PageDescriptionLabel.Caption := '';
  UninstallProgressForm.CancelButton.Enabled := True;
  UninstallProgressForm.CancelButton.ModalResult := mrCancel;

  if UninstallProgressForm.ShowModal = mrCancel then Abort;

  UninstallButton.Visible := False;
  UninstallProgressForm.PageNameLabel.Caption := OriginalPageNameLabel;
  UninstallProgressForm.PageDescriptionLabel.Caption := OriginalPageDescriptionLabel;
  UninstallProgressForm.CancelButton.Enabled := OriginalCancelButtonEnabled;
  UninstallProgressForm.CancelButton.ModalResult := OriginalCancelButtonModalResult;

  UninstallProgressForm.InnerNotebook.ActivePage := UninstallProgressForm.InstallingPage;

  DeleteModelsChecked := DeleteModelsCheckbox.Checked;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then begin
    RemovePath(ExpandConstant('{app}'));
  end;
  if CurUninstallStep = usDone then begin
    { A models directory chosen in Settings is outside the data directory and
      is never touched. }
    if DeleteModelsChecked then begin
      Log('removing the data directory and its models');
      DelTree(DataDir(), True, True, True);
    end else begin
      Log('removing the data directory, keeping its models');
      DelTreeExcept(DataDir(), 'models');
      RemoveDir(DataDir());
    end;
  end;
end;

procedure TaskKill(FileName: String);
var
  ResultCode: Integer;
begin
  Exec('taskkill.exe', '/f /t /im ' + '"' + FileName + '"', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;
