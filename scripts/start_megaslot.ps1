<#
.SYNOPSIS
    1-Click Windows + WSL2 Console Launcher for MegaSlot (megaslot-serve).

.DESCRIPTION
    Starts the optional Windows AMD ADL2 GPU telemetry bridge, optional workspace
    .clm hunk watcher, and megaslot-serve inside WSL2 (AMD RX 7900 XTX ROCm 10.3
    or CUDA). Polls /health until ready, opens the Web UI once, and guarantees
    clean shutdown of all spawned processes on exit or Ctrl+C.

    Compatible with Windows PowerShell 5.1 and PowerShell 7+ (pwsh).
#>
[CmdletBinding()]
param(
    [string]$Model = "",
    [string]$Binary = "",
    [int]$Port = 0,
    [int]$StudioPort = 0,
    [string]$BindHost = "",
    [int]$VramArenaMiB = 0,
    [int]$MaxContext = 0,
    [string]$KvCache = "",
    [string]$ClmPath = "",
    [string]$SpillDir = "",
    [int]$SpillGiB = 0,
    [string]$LivingCoreDir = "",
    [string]$MslotCache = "",
    [switch]$NoMslotCache,
    [switch]$Mtp,
    [switch]$NoMtp,
    [string]$HipVisibleDevices = "1",
    [string]$RocmLibDir = "",
    [switch]$Monitor2,
    [switch]$Studio,
    [switch]$NoStudio,
    [switch]$NoBrowser,
    [switch]$NoGpuBridge,
    [string]$WatchRepo = "",
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun,
    [string]$TelemetryFile = "",
    [string]$WslDistro = "",
    [int]$HealthTimeoutSec = 90
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Get-EnvOrDefault {
    param(
        [string]$Value,
        [string]$EnvName,
        [string]$DefaultValue,
        [bool]$ExplicitlyBound
    )
    if ($ExplicitlyBound) {
        return $Value
    }
    $envVal = [Environment]::GetEnvironmentVariable($EnvName)
    if (-not [string]::IsNullOrEmpty($envVal)) {
        return $envVal
    }
    return $DefaultValue
}

function Get-EnvIntOrDefault {
    param(
        [int]$Value,
        [string]$EnvName,
        [int]$DefaultValue,
        [bool]$ExplicitlyBound
    )
    if ($ExplicitlyBound) {
        return $Value
    }
    $envVal = [Environment]::GetEnvironmentVariable($EnvName)
    if (-not [string]::IsNullOrEmpty($envVal)) {
        $parsed = 0
        if ([int]::TryParse($envVal, [ref]$parsed)) {
            return $parsed
        }
        throw "Invalid integer value in environment variable $EnvName='$envVal'"
    }
    return $DefaultValue
}

function ConvertTo-WslPath {
    param([string]$Path)
    if ([string]::IsNullOrEmpty($Path)) {
        return ""
    }
    # \\wsl.localhost\<distro>\... or \\wsl$\<distro>\...
    if ($Path -match '^\\\\(?:wsl\.localhost|wsl\$)\\[^\\]+(?:\\(.*))?$') {
        $rest = ""
        if ($null -ne $Matches[1]) {
            $rest = ($Matches[1] -replace '\\', '/')
        }
        return "/$rest"
    }
    # Windows drive path: C:\... or C:/... or C:
    if ($Path -match '^([A-Za-z]):(?:[\\/](.*))?$') {
        $drive = $Matches[1].ToLowerInvariant()
        $rest = ""
        if ($null -ne $Matches[2]) {
            $rest = ($Matches[2] -replace '\\', '/')
        }
        if ([string]::IsNullOrEmpty($rest)) {
            return "/mnt/$drive"
        }
        return "/mnt/$drive/$rest"
    }
    return $Path
}

function ConvertTo-BashSingleQuoted {
    param([string]$Value)
    $escaped = $Value -replace "'", "'\''"
    return "'$escaped'"
}

function Format-WinArg {
    param([string]$Value)
    if ($Value.Length -eq 0) {
        return '""'
    }
    if ($Value -notmatch '[\s"]') {
        return $Value
    }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    for ($i = 0; $i -lt $Value.Length; $i++) {
        $ch = $Value[$i]
        if ($ch -eq '\') {
            $backslashes++
        } elseif ($ch -eq '"') {
            [void]$sb.Append('\', ($backslashes * 2) + 1)
            [void]$sb.Append('"')
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) {
                [void]$sb.Append('\', $backslashes)
                $backslashes = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($backslashes -gt 0) {
        [void]$sb.Append('\', $backslashes * 2)
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Join-WinCommandLine {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $parts = @((Format-WinArg $Executable))
    foreach ($a in $Arguments) {
        $parts += (Format-WinArg $a)
    }
    return ($parts -join ' ')
}

function Resolve-PythonSpec {
    $candidates = @("python", "python3", "py")
    foreach ($name in $candidates) {
        $cmd = Get-Command -Name $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $cmd) {
            if ($name -eq "py") {
                return @{
                    Exe = $cmd.Source
                    PrefixArgs = @("-3")
                }
            }
            return @{
                Exe = $cmd.Source
                PrefixArgs = @()
            }
        }
    }
    return $null
}

function Stop-ChildProcess {
    param(
        [System.Diagnostics.Process]$Process,
        [string]$Label,
        [int]$GraceMs = 2000
    )
    if ($null -eq $Process) {
        return
    }
    try {
        if ($Process.HasExited) {
            return
        }
    } catch {
        return
    }
    Write-Host "[start_megaslot] Stopping $Label (PID $($Process.Id))..."
    try {
        $null = $Process.CloseMainWindow()
    } catch {
    }
    try {
        if (-not $Process.WaitForExit($GraceMs)) {
            $Process.Kill()
            $null = $Process.WaitForExit(3000)
        }
    } catch {
        try {
            Stop-Process -Id $Process.Id -Force -ErrorAction SilentlyContinue
        } catch {
        }
    } finally {
        try {
            $Process.Dispose()
        } catch {
        }
    }
}

function Test-HealthEndpoint {
    param([string]$Url)
    try {
        $resp = Invoke-WebRequest -Uri $Url -Method Get -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 300)
    } catch {
        return $false
    }
}

# --- Resolve all parameters (explicit > env > default) ---
$CoreV6Model = "/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw"
$SwiftV5Model = "/home/hornung/AI/nemochonk/models/Swift-NemoChonk-95B-v5-EXL3"
$DefaultMslotCacheDir = "/home/hornung/AI/nemochonk/cache"
$DefaultModel = $SwiftV5Model
if (-not $PSBoundParameters.ContainsKey("Model") -and [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable("MEGASLOT_MODEL"))) {
    $wslCheck = Get-Command -Name "wsl.exe" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $wslCheck) {
        try {
            $checkArgs = @()
            if (-not [string]::IsNullOrEmpty($WslDistro)) { $checkArgs += @("-d", $WslDistro) }
            $checkArgs += @("-e", "bash", "-c", '(test -f "$1/config.json" || test -f "$1/params.json") && ls "$1"/*.safetensors >/dev/null 2>&1', "_", $CoreV6Model)
            & $wslCheck.Source @checkArgs 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $DefaultModel = $CoreV6Model }
        } catch {
        }
    }
}
$Model = Get-EnvOrDefault $Model "MEGASLOT_MODEL" $DefaultModel ($PSBoundParameters.ContainsKey("Model"))
$Binary = Get-EnvOrDefault $Binary "MEGASLOT_BINARY" "/home/hornung/AI/nemochonk/builds/feat-nemochonk/megaslot-serve" ($PSBoundParameters.ContainsKey("Binary"))
$Port = Get-EnvIntOrDefault $Port "MEGASLOT_PORT" 4481 ($PSBoundParameters.ContainsKey("Port"))
$StudioPort = Get-EnvIntOrDefault $StudioPort "MEGASLOT_STUDIO_PORT" 4482 ($PSBoundParameters.ContainsKey("StudioPort"))
$BindHost = Get-EnvOrDefault $BindHost "MEGASLOT_HOST" "0.0.0.0" ($PSBoundParameters.ContainsKey("BindHost"))
$VramArenaMiB = Get-EnvIntOrDefault $VramArenaMiB "MEGASLOT_VRAM_ARENA_MIB" 23300 ($PSBoundParameters.ContainsKey("VramArenaMiB"))
$MaxContext = Get-EnvIntOrDefault $MaxContext "MEGASLOT_MAX_CONTEXT" 262144 ($PSBoundParameters.ContainsKey("MaxContext"))
$KvCache = Get-EnvOrDefault $KvCache "MEGASLOT_KV_CACHE" "kvarn-k4v2" ($PSBoundParameters.ContainsKey("KvCache"))
$ClmPath = Get-EnvOrDefault $ClmPath "MEGASLOT_CLM_PATH" "./cache/swift_v5.clm" ($PSBoundParameters.ContainsKey("ClmPath"))
$SpillDir = Get-EnvOrDefault $SpillDir "MEGASLOT_SPILL_DIR" "/tmp/megaslot_spill" ($PSBoundParameters.ContainsKey("SpillDir"))
$SpillGiB = Get-EnvIntOrDefault $SpillGiB "MEGASLOT_SPILL_GIB" 25 ($PSBoundParameters.ContainsKey("SpillGiB"))
$LivingCoreDir = Get-EnvOrDefault $LivingCoreDir "MEGASLOT_LIVING_CORE_DIR" "./data/living_core" ($PSBoundParameters.ContainsKey("LivingCoreDir"))
if ($NoMslotCache) {
    $MslotCache = ""
} else {
    $MslotCache = Get-EnvOrDefault $MslotCache "MEGASLOT_MSLOT_CACHE" $DefaultMslotCacheDir ($PSBoundParameters.ContainsKey("MslotCache"))
}
$RocmLibDir = Get-EnvOrDefault $RocmLibDir "MEGASLOT_ROCM_LIB_DIR" "/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib" ($PSBoundParameters.ContainsKey("RocmLibDir"))
$WslDistro = Get-EnvOrDefault $WslDistro "MEGASLOT_WSL_DISTRO" "" ($PSBoundParameters.ContainsKey("WslDistro"))

if (-not $PSBoundParameters.ContainsKey("HipVisibleDevices")) {
    $envHip = [Environment]::GetEnvironmentVariable("HIP_VISIBLE_DEVICES")
    if ($null -ne $envHip -and $envHip -ne "") {
        $HipVisibleDevices = $envHip
    } else {
        $HipVisibleDevices = "1"
    }
}

if ($Port -lt 1 -or $Port -gt 65535) {
    throw "-Port must be between 1 and 65535 (got $Port)"
}
if ($StudioPort -lt 1 -or $StudioPort -gt 65535) {
    throw "-StudioPort must be between 1 and 65535 (got $StudioPort)"
}
if ($VramArenaMiB -lt 1) {
    throw "-VramArenaMiB must be >= 1 (got $VramArenaMiB)"
}
if ($MaxContext -lt 1) {
    throw "-MaxContext must be >= 1 (got $MaxContext)"
}
if ($SpillGiB -lt 1) {
    throw "-SpillGiB must be >= 1 (got $SpillGiB)"
}
if ($HealthTimeoutSec -lt 1) {
    throw "-HealthTimeoutSec must be >= 1 (got $HealthTimeoutSec)"
}

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrEmpty($ScriptDir)) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$BridgeScript = Join-Path $ScriptDir "win_gpu_telemetry_bridge.py"
$ClmSyncScript = Join-Path $ScriptDir "megaslot_clm_sync.py"
$StudioScript = Join-Path (Split-Path -Parent $ScriptDir) "studio\megaslot_studio.py"

$TempRoot = $env:TEMP
if ([string]::IsNullOrEmpty($TempRoot)) {
    $TempRoot = [System.IO.Path]::GetTempPath().TrimEnd('\', '/')
}
if (-not $PSBoundParameters.ContainsKey("TelemetryFile") -or [string]::IsNullOrEmpty($TelemetryFile)) {
    $TelemetryFile = Join-Path $TempRoot "megaslot_gpu_telemetry.json"
}

$PassTelemetryFlag = (-not $NoGpuBridge) -or $PSBoundParameters.ContainsKey("TelemetryFile")
$TelemetryWslPath = ConvertTo-WslPath $TelemetryFile
$ModelWslPath = ConvertTo-WslPath $Model
$BinaryWslPath = ConvertTo-WslPath $Binary
$ClmWslPath = ConvertTo-WslPath $ClmPath
$SpillWslPath = ConvertTo-WslPath $SpillDir
$LivingCoreWslPath = ConvertTo-WslPath $LivingCoreDir
$MslotCacheWslPath = ConvertTo-WslPath $MslotCache
$MslotCacheIsDir = $false
if (-not [string]::IsNullOrEmpty($MslotCacheWslPath) -and ($MslotCacheWslPath -notmatch '\.mslot$')) {
    $MslotCacheIsDir = $true
    if (-not $MslotCacheWslPath.EndsWith("/")) {
        $MslotCacheWslPath = "$MslotCacheWslPath/"
    }
}
$RocmLibWslPath = ConvertTo-WslPath $RocmLibDir

$BaseUrl = "http://127.0.0.1:$Port"
$HealthUrl = "$BaseUrl/health"
$StudioUrl = "http://127.0.0.1:$StudioPort/"
if ($Studio -and -not $NoStudio) {
    $UiUrl = $StudioUrl
} elseif ($Monitor2) {
    $UiUrl = "$BaseUrl/?mode=monitor2"
} else {
    $UiUrl = "$BaseUrl/"
}

$PythonSpec = Resolve-PythonSpec
$PythonDisplayExe = "python"
$PythonPrefixArgs = @()
if ($null -ne $PythonSpec) {
    $PythonDisplayExe = $PythonSpec.Exe
    $PythonPrefixArgs = $PythonSpec.PrefixArgs
}

$BridgeArgs = @()
$BridgeCmdLine = "(disabled)"
if (-not $NoGpuBridge) {
    $BridgeArgs = $PythonPrefixArgs + @($BridgeScript, "--out", $TelemetryFile, "--interval", "0.5")
    $BridgeCmdLine = Join-WinCommandLine -Executable $PythonDisplayExe -Arguments $BridgeArgs
}

$StudioArgs = @()
$StudioCmdLine = "(disabled)"
if (-not $NoStudio) {
    # Launcher owns the single GPU bridge lifecycle; pass --no-gpu-bridge to avoid duplicate spawns.
    $StudioArgs = $PythonPrefixArgs + @($StudioScript, "--port", "$StudioPort", "--engine-url", $BaseUrl, "--no-gpu-bridge")
    $StudioCmdLine = Join-WinCommandLine -Executable $PythonDisplayExe -Arguments $StudioArgs
}

$WatcherArgs = @()
$WatcherCmdLine = "(disabled)"
$WatchRepoResolved = ""
if (-not [string]::IsNullOrEmpty($WatchRepo)) {
    if ($DryRun) {
        $WatchRepoResolved = $WatchRepo
    } else {
        $WatchRepoResolved = (Resolve-Path -LiteralPath $WatchRepo -ErrorAction Stop).ProviderPath
    }
    $WatcherArgs = $PythonPrefixArgs + @($ClmSyncScript, "--watch", $WatchRepoResolved, "--url", $BaseUrl, "--best-effort")
    $WatcherCmdLine = Join-WinCommandLine -Executable $PythonDisplayExe -Arguments $WatcherArgs
}

# Build megaslot-serve CLI arguments (inside WSL bash)
$ServeArgv = @(
    $BinaryWslPath,
    "--model", $ModelWslPath,
    "--host", $BindHost,
    "--port", "$Port",
    "--vram-arena-mib", "$VramArenaMiB",
    "--max-context", "$MaxContext",
    "--kv-cache", $KvCache
)
if (-not [string]::IsNullOrEmpty($ClmWslPath)) {
    $ServeArgv += @("--clm-path", $ClmWslPath)
}
if (-not [string]::IsNullOrEmpty($SpillWslPath)) {
    $ServeArgv += @("--prefix-spill-dir", $SpillWslPath, "--prefix-spill-gib", "$SpillGiB")
}
if (-not [string]::IsNullOrEmpty($LivingCoreWslPath)) {
    $ServeArgv += @("--living-core-dir", $LivingCoreWslPath)
}
if (-not [string]::IsNullOrEmpty($MslotCacheWslPath)) {
    $ServeArgv += @("--mslot-cache", $MslotCacheWslPath)
}
# Auto-omit --mtp on Stage-2 Core v6 (no MTP weights yet); allow explicit -Mtp / -NoMtp override.
$EnableMtp = $false
if ($Mtp -and -not $NoMtp) {
    $EnableMtp = $true
} elseif (-not $NoMtp -and $ModelWslPath -notmatch "Core-v6") {
    $wslCheckMtp = Get-Command -Name "wsl.exe" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $wslCheckMtp -and $ModelWslPath.StartsWith("/")) {
        try {
            $mArgs = @()
            if (-not [string]::IsNullOrEmpty($WslDistro)) { $mArgs += @("-d", $WslDistro) }
            $mtpProbe = 'd="$1"; ls "$d"/*mtp* "$d"/companion/*mtp* >/dev/null 2>&1 && exit 0; if [ -f "$d/config.json" ] && grep -Eq "\"num_nextn_predict_layers\"[[:space:]]*:[[:space:]]*[1-9]|\"mtp\"" "$d/config.json" 2>/dev/null; then exit 0; fi; if [ -f "$d/model.safetensors.index.json" ] && grep -qi "\"mtp\"" "$d/model.safetensors.index.json" 2>/dev/null; then exit 0; fi; exit 1'
            $mArgs += @("-e", "bash", "-c", $mtpProbe, "_", $ModelWslPath)
            & $wslCheckMtp.Source @mArgs 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $EnableMtp = $true }
        } catch {
        }
    }
}
if ($EnableMtp) {
    $ServeArgv += @("--mtp")
}
if ($PassTelemetryFlag -and -not [string]::IsNullOrEmpty($TelemetryWslPath)) {
    $ServeArgv += @("--gpu-telemetry-file", $TelemetryWslPath)
}
foreach ($ea in $ExtraArgs) {
    if ($null -ne $ea) {
        $ServeArgv += $ea
    }
}

$QuotedServeCmd = ($ServeArgv | ForEach-Object { ConvertTo-BashSingleQuoted $_ }) -join ' '
$PidFile = "/tmp/megaslot_serve_${Port}_${PID}.pid"
$QuotedPidFile = ConvertTo-BashSingleQuoted $PidFile

$BashParts = @()
$BashParts += "set -e"
if (-not [string]::IsNullOrEmpty($HipVisibleDevices)) {
    $BashParts += "export HIP_VISIBLE_DEVICES=$(ConvertTo-BashSingleQuoted $HipVisibleDevices)"
}
if (-not [string]::IsNullOrEmpty($RocmLibWslPath)) {
    $qRocm = ConvertTo-BashSingleQuoted $RocmLibWslPath
    $BashParts += "if [ -d $qRocm ]; then export LD_LIBRARY_PATH=$qRocm`"`${LD_LIBRARY_PATH:+:`$LD_LIBRARY_PATH}`"; fi"
}
if (-not [string]::IsNullOrEmpty($SpillWslPath)) {
    $BashParts += "mkdir -p $(ConvertTo-BashSingleQuoted $SpillWslPath)"
}
if (-not [string]::IsNullOrEmpty($LivingCoreWslPath)) {
    $BashParts += "mkdir -p $(ConvertTo-BashSingleQuoted $LivingCoreWslPath)"
}
if (-not [string]::IsNullOrEmpty($ClmWslPath)) {
    $BashParts += "mkdir -p `"`$(dirname $(ConvertTo-BashSingleQuoted $ClmWslPath))`""
}
if (-not [string]::IsNullOrEmpty($MslotCacheWslPath)) {
    if ($MslotCacheIsDir) {
        $BashParts += "mkdir -p $(ConvertTo-BashSingleQuoted $MslotCacheWslPath)"
    } else {
        $BashParts += "mkdir -p `"`$(dirname $(ConvertTo-BashSingleQuoted $MslotCacheWslPath))`""
    }
}
$BashParts += "echo `"`$`$`" > $QuotedPidFile"
$BashParts += "trap `"rm -f $QuotedPidFile`" EXIT"
$BashParts += "exec $QuotedServeCmd"
$BashScript = $BashParts -join "; "

$WslArgs = @()
if (-not [string]::IsNullOrEmpty($WslDistro)) {
    $WslArgs += @("-d", $WslDistro)
}
$WslArgs += @("-e", "bash", "-lc", $BashScript)
$WslCmdLine = Join-WinCommandLine -Executable "wsl" -Arguments $WslArgs

if ($DryRun) {
    Write-Host "=== MegaSlot Launcher (DryRun) ==="
    Write-Host "Model:            $ModelWslPath"
    Write-Host "Binary:           $BinaryWslPath"
    Write-Host "Bind:             ${BindHost}:${Port}"
    Write-Host "UiUrl:            $UiUrl"
    Write-Host "HealthUrl:        $HealthUrl"
    Write-Host "StudioUrl:        $(if ($NoStudio) { '(disabled)' } else { $StudioUrl })"
    Write-Host "VramArenaMiB:     $VramArenaMiB"
    Write-Host "MaxContext:       $MaxContext"
    Write-Host "KvCache:          $KvCache"
    Write-Host "ClmPath:          $ClmWslPath"
    Write-Host "SpillDir:         $SpillWslPath (${SpillGiB} GiB)"
    Write-Host "LivingCoreDir:    $LivingCoreWslPath"
    if (-not [string]::IsNullOrEmpty($MslotCacheWslPath)) {
        Write-Host "MslotCache:       $MslotCacheWslPath"
    }
    Write-Host "HipVisibleDev:    $(if ([string]::IsNullOrEmpty($HipVisibleDevices)) { '(inherit)' } else { $HipVisibleDevices })"
    Write-Host "RocmLibDir:       $RocmLibWslPath"
    if ($PassTelemetryFlag) {
        Write-Host "TelemetryWinPath: $TelemetryFile"
        Write-Host "TelemetryWslPath: $TelemetryWslPath"
    } else {
        Write-Host "TelemetryWinPath: (disabled)"
        Write-Host "TelemetryWslPath: (disabled)"
    }
    Write-Host "OpenBrowser:      $(-not $NoBrowser)"
    Write-Host "GpuBridgeCommand: $BridgeCmdLine"
    Write-Host "StudioCommand:    $StudioCmdLine"
    Write-Host "ClmWatcherCommand: $WatcherCmdLine"
    Write-Host "WslCommand:       $WslCmdLine"
    exit 0
}

if ($null -eq $PythonSpec -and (-not $NoGpuBridge -or -not $NoStudio -or -not [string]::IsNullOrEmpty($WatchRepoResolved))) {
    throw "Python executable not found in PATH (needed for GPU bridge / Studio Chat / CLM watcher). Pass -NoGpuBridge -NoStudio or install Python 3."
}
if (-not $NoGpuBridge -and -not (Test-Path -LiteralPath $BridgeScript)) {
    throw "GPU telemetry bridge script not found: $BridgeScript"
}
if (-not $NoStudio -and -not (Test-Path -LiteralPath $StudioScript)) {
    throw "MegaSlot Studio script not found: $StudioScript"
}
if (-not [string]::IsNullOrEmpty($WatchRepoResolved) -and -not (Test-Path -LiteralPath $ClmSyncScript)) {
    throw "CLM sync script not found: $ClmSyncScript"
}

$WslCmd = Get-Command -Name "wsl.exe" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $WslCmd) {
    $WslCmd = Get-Command -Name "wsl" -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
}
if ($null -eq $WslCmd) {
    throw "wsl.exe not found in PATH. Enable WSL2 to launch megaslot-serve."
}
$WslExe = $WslCmd.Source

$bridgeProc = $null
$studioProc = $null
$watcherProc = $null
$serverProc = $null
$exitCode = 0

try {
    Write-Host "[start_megaslot] UI URL:     $UiUrl"
    Write-Host "[start_megaslot] Health URL: $HealthUrl"
    if (-not $NoStudio) {
        Write-Host "[start_megaslot] Studio URL: $StudioUrl"
    }

    # 1. Start Windows AMD ADL2 GPU telemetry bridge
    if (-not $NoGpuBridge) {
        $bridgeArgStr = ($BridgeArgs | ForEach-Object { Format-WinArg $_ }) -join ' '
        Write-Host "[start_megaslot] Starting GPU telemetry bridge -> $TelemetryFile"
        $bridgeProc = Start-Process -FilePath $PythonSpec.Exe -ArgumentList $bridgeArgStr -NoNewWindow -PassThru
    }

    # 2. Start MegaSlot Studio Chat UI (zero-dependency Python server)
    if (-not $NoStudio) {
        $studioArgStr = ($StudioArgs | ForEach-Object { Format-WinArg $_ }) -join ' '
        Write-Host "[start_megaslot] Starting MegaSlot Studio Chat -> $StudioUrl"
        $studioProc = Start-Process -FilePath $PythonSpec.Exe -ArgumentList $studioArgStr -NoNewWindow -PassThru
    }

    # 3. Start optional workspace -> .clm hunk watcher
    if (-not [string]::IsNullOrEmpty($WatchRepoResolved)) {
        $watcherArgStr = ($WatcherArgs | ForEach-Object { Format-WinArg $_ }) -join ' '
        Write-Host "[start_megaslot] Starting CLM watcher on $WatchRepoResolved"
        $watcherProc = Start-Process -FilePath $PythonSpec.Exe -ArgumentList $watcherArgStr -NoNewWindow -PassThru
    }

    # 3. Start megaslot-serve in WSL2
    $wslArgStr = ($WslArgs | ForEach-Object { Format-WinArg $_ }) -join ' '
    Write-Host "[start_megaslot] Launching megaslot-serve via WSL2..."
    $serverProc = Start-Process -FilePath $WslExe -ArgumentList $wslArgStr -NoNewWindow -PassThru

    # 4. Wait for /health up to HealthTimeoutSec and open browser once when ready
    $browserOpened = [bool]$NoBrowser
    $healthTimedOut = $false
    $nextHealthPoll = [DateTime]::UtcNow
    $deadline = [DateTime]::UtcNow.AddSeconds($HealthTimeoutSec)

    while (-not $serverProc.HasExited) {
        if (-not $browserOpened -and -not $healthTimedOut) {
            $now = [DateTime]::UtcNow
            if ($now -ge $nextHealthPoll) {
                if (Test-HealthEndpoint -Url $HealthUrl) {
                    Write-Host "[start_megaslot] Server healthy! Opening $UiUrl"
                    Start-Process $UiUrl | Out-Null
                    $browserOpened = $true
                } elseif ($now -ge $deadline) {
                    Write-Warning "[start_megaslot] Timed out waiting ${HealthTimeoutSec}s for $HealthUrl; continuing without auto-opening browser."
                    $healthTimedOut = $true
                } else {
                    $nextHealthPoll = $now.AddSeconds(1)
                }
            }
        }
        Start-Sleep -Milliseconds 250
    }

    $exitCode = $serverProc.ExitCode
    Write-Host "[start_megaslot] megaslot-serve exited with code $exitCode"
}
finally {
    # 5. Clean shutdown: stop WSL server via PID file (SIGTERM -> grace -> SIGKILL), then watcher & bridge.
    if ($null -ne $serverProc) {
        $serverRunning = $false
        try {
            $serverRunning = (-not $serverProc.HasExited)
        } catch {
            $serverRunning = $false
        }
        if ($serverRunning) {
            Write-Host "[start_megaslot] Sending SIGTERM to megaslot-serve inside WSL2..."
            $killScript = "if [ -f $QuotedPidFile ]; then p=`$(cat $QuotedPidFile 2>/dev/null || true); if [ -n `"`$p`" ]; then kill -TERM `"`$p`" 2>/dev/null || true; fi; fi"
            $killArgs = @()
            if (-not [string]::IsNullOrEmpty($WslDistro)) {
                $killArgs += @("-d", $WslDistro)
            }
            $killArgs += @("-e", "bash", "-lc", $killScript)
            try {
                & $WslExe @killArgs 2>$null | Out-Null
            } catch {
            }
            try {
                if (-not $serverProc.WaitForExit(5000)) {
                    Write-Warning "[start_megaslot] Server did not exit after SIGTERM; sending SIGKILL..."
                    $hardKillScript = "if [ -f $QuotedPidFile ]; then p=`$(cat $QuotedPidFile 2>/dev/null || true); if [ -n `"`$p`" ]; then kill -KILL `"`$p`" 2>/dev/null || true; fi; rm -f $QuotedPidFile; fi"
                    $hardArgs = @()
                    if (-not [string]::IsNullOrEmpty($WslDistro)) {
                        $hardArgs += @("-d", $WslDistro)
                    }
                    $hardArgs += @("-e", "bash", "-lc", $hardKillScript)
                    & $WslExe @hardArgs 2>$null | Out-Null
                    $null = $serverProc.WaitForExit(2000)
                }
            } catch {
            }
        }
        # Always remove stale pidfile even if process already exited abnormally.
        $cleanArgs = @()
        if (-not [string]::IsNullOrEmpty($WslDistro)) {
            $cleanArgs += @("-d", $WslDistro)
        }
        $cleanArgs += @("-e", "bash", "-lc", "rm -f $QuotedPidFile")
        try {
            & $WslExe @cleanArgs 2>$null | Out-Null
        } catch {
        }
        Stop-ChildProcess -Process $serverProc -Label "wsl megaslot-serve wrapper" -GraceMs 1000
    }

    Stop-ChildProcess -Process $watcherProc -Label "CLM watcher" -GraceMs 1500
    Stop-ChildProcess -Process $studioProc -Label "MegaSlot Studio Chat" -GraceMs 1500
    Stop-ChildProcess -Process $bridgeProc -Label "GPU telemetry bridge" -GraceMs 1500
}

exit $exitCode
