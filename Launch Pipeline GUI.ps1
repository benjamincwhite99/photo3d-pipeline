$ErrorActionPreference = "Stop"

$Port = if ($env:PHOTO3D_GUI_PORT) { [int]$env:PHOTO3D_GUI_PORT } else { 5151 }
$Distro = if ($env:PHOTO3D_WSL_DISTRO) { $env:PHOTO3D_WSL_DISTRO } else { "Ubuntu-24.04" }
$NgrokDomain = if ($env:PHOTO3D_NGROK_DOMAIN) { $env:PHOTO3D_NGROK_DOMAIN } else { "satiable-stagnate-unissued.ngrok-free.dev" }
$WorkerUrl = "http://127.0.0.1:$Port"

function Test-Worker {
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$WorkerUrl/api/config" -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Wait-Worker {
    param([int]$Seconds = 30)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-Worker) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Test-WslDistro {
    & wsl.exe -d $Distro -- true *> $null
    return $LASTEXITCODE -eq 0
}

function Get-NgrokPath {
    if ($env:NGROK_EXE -and (Test-Path -LiteralPath $env:NGROK_EXE)) {
        return $env:NGROK_EXE
    }
    $cmd = Get-Command ngrok -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Get-NgrokTunnel {
    try {
        $api = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2
        foreach ($tunnel in $api.tunnels) {
            $addr = [string]$tunnel.config.addr
            $publicUrl = [string]$tunnel.public_url
            if (($addr -eq $Port -or $addr -eq "localhost:$Port" -or $addr -eq "127.0.0.1:$Port" -or $addr -eq "http://localhost:$Port" -or $addr -eq "http://127.0.0.1:$Port") -and
                ($publicUrl -like "https://$NgrokDomain*")) {
                return $publicUrl
            }
        }
    } catch {
        return $null
    }
    return $null
}

function Wait-NgrokTunnel {
    param([int]$Seconds = 15)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        $url = Get-NgrokTunnel
        if ($url) { return $url }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

if (-not (Test-Worker)) {
    if (-not (Test-WslDistro)) {
        $currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
        Write-Host "WSL distro '$Distro' is not visible to this Windows user: $currentUser"
        Write-Host "WSL distros are registered per user. Run this launcher from the Windows account that owns the worker WSL install, or set PHOTO3D_WSL_DISTRO if the distro has a different name."
        exit 1
    }

    Write-Host "Starting pipeline server in WSL ($Distro)..."
    Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", $Distro, "--", "/home/ben/run_photo3d_gui.sh") -WindowStyle Minimized
    if (-not (Wait-Worker -Seconds 30)) {
        Write-Host "Server did not come up after 30s. Check that WSL/$Distro is installed and try again."
        exit 1
    }
}

$existingTunnel = Get-NgrokTunnel
if ($existingTunnel) {
    Write-Host "ngrok tunnel already running: $existingTunnel"
} else {
    # ngrok's local API (127.0.0.1:4040) is reachable from Windows either way —
    # WSL2 auto-forwards listening ports to the Windows host — so it doesn't
    # matter which side actually launches the ngrok process. Prefer a
    # Windows-native ngrok.exe if one's on PATH; otherwise launch it inside
    # WSL, since that's where ngrok is actually installed on this machine.
    $ngrok = Get-NgrokPath
    if ($ngrok) {
        Write-Host "Starting ngrok tunnel (Windows): https://$NgrokDomain -> $WorkerUrl"
        Start-Process -FilePath $ngrok -ArgumentList @("http", "--url=$NgrokDomain", "$Port") -WindowStyle Minimized
    } else {
        # A raw `bash -lc "nohup ... & disown"` passed through Start-Process's
        # ArgumentList doesn't reliably survive as a detached background
        # process (Windows-side argument quoting mangles the shell operators)
        # — use a dedicated script instead, same pattern as
        # run_photo3d_gui.sh: `exec` the tunnel in the foreground of its own
        # minimized wsl.exe window.
        Write-Host "Starting ngrok tunnel in WSL ($Distro): https://$NgrokDomain -> $WorkerUrl"
        Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", $Distro, "--", "/home/ben/run_ngrok_tunnel.sh") -WindowStyle Minimized
    }
    $startedTunnel = Wait-NgrokTunnel -Seconds 15
    if ($startedTunnel) {
        Write-Host "ngrok tunnel ready: $startedTunnel"
    } else {
        Write-Host "Worker GUI is running, but ngrok did not report ready on http://127.0.0.1:4040 within 15s."
        Write-Host "Check the ngrok window (or run ~/run_ngrok_tunnel.sh manually in WSL) for an auth/domain error, then rerun this launcher."
    }
}

$edge = Get-Command msedge -ErrorAction SilentlyContinue
if ($edge) {
    Start-Process -FilePath $edge.Source -ArgumentList @("--app=$WorkerUrl/", "--window-size=1200,850")
} else {
    Start-Process $WorkerUrl
}
