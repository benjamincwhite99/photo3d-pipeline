[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path

function Add-WorkspaceRepository {
    param(
        [Parameter(Mandatory)] [string] $Path,
        [Parameter(Mandatory)] [string] $Remote
    )

    $Target = Join-Path $Root $Path
    if (Test-Path -LiteralPath (Join-Path $Target '.git')) {
        Write-Host "$Path already present"
        return
    }
    if (Test-Path -LiteralPath $Target) {
        throw "Refusing to replace existing non-repository path: $Target"
    }
    git clone $Remote $Target
    if ($LASTEXITCODE -ne 0) {
        throw "git clone failed for $Remote"
    }
}

Add-WorkspaceRepository -Path 'colmap-trellis' -Remote 'https://github.com/benjamincwhite99/colmap-trellis.git'
Add-WorkspaceRepository -Path 'trellis2-vram-test' -Remote 'https://github.com/benjamincwhite99/trellis2-vram-test.git'
Add-WorkspaceRepository -Path 'vggt-dsine-refiner' -Remote 'https://github.com/benjamincwhite99/vggt-dsine-refiner.git'

Write-Host "Workspace repositories are present under $Root"
