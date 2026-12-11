param(
    [string]$ShortcutName = ""
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "EntraineurIA.exe"

if (-not (Test-Path -LiteralPath $exe)) {
    Write-Output "[ERREUR] EntraineurIA.exe introuvable : $exe"
    exit 1
}

if ([string]::IsNullOrWhiteSpace($ShortcutName)) {
    # Construit le nom avec un caractere accentue sans dependre de l'encodage.
    $ShortcutName = "Entra" + [char]0x00EE + "neur IA"
}

$startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
if (-not (Test-Path -LiteralPath $startMenu)) {
    New-Item -ItemType Directory -Path $startMenu -Force | Out-Null
}

$lnkPath = Join-Path $startMenu ($ShortcutName + ".lnk")
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($lnkPath)
$shortcut.TargetPath = $exe
$shortcut.WorkingDirectory = $root
$shortcut.Description = "Entraineur IA - creation et entrainement d'IA locales"
$icon = Join-Path $root "app\icon.ico"
if (Test-Path -LiteralPath $icon) {
    $shortcut.IconLocation = "$icon,0"
}
$shortcut.Save()

Write-Output "[OK] Raccourci cree : $lnkPath"
