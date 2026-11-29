param(
    [string]$Image = "registry.agibot.com/genie-sim/geniesim4:latest",
    [string]$Name = "geniesim",
    [string]$Repo = "D:/PublicSemanticSpace/_external/agibot/genie_sim",
    [string]$Cache = "D:/Docker/geniesim-cache",
    [int]$WaitMinutes = 15
)

$ErrorActionPreference = "Continue"

if (-not (Test-Path $Repo)) {
    throw "Repo not found: $Repo"
}

# Isaac Sim cache layout expected by docker/start.sh.
$dirs = @(
    "cache/main/ov", "cache/main/warp", "cache/main/kit", "cache/main/pip",
    "cache/main/numba", "cache/computecache", "config",
    "data/documents", "data/Kit", "logs", "pkg"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Cache $d) | Out-Null
}

# Recreate the container.
& docker rm -f $Name 2>$null | Out-Null

$dockerArgs = @(
    "run", "-d", "--name", $Name, "--init",
    "--gpus", "all", "--privileged",
    "-e", "ACCEPT_EULA=Y",
    "-e", "OMNI_KIT_ACCEPT_EULA=Y",
    "-e", "PRIVACY_CONSENT=Y",
    "-e", "HOST_UID=1000",
    "-e", "HOST_GID=1000",
    "-e", "ROS_DISTRO=jazzy",
    "-e", "GENIESIM_PY_CMD=python3",
    "-e", "GENIESIM_BREAK_SYSTEM_PKGS=1",
    "-v", "$Cache/cache/main:/home/isaac-sim/.cache:rw",
    "-v", "$Cache/cache/computecache:/home/isaac-sim/.nv/ComputeCache:rw",
    "-v", "$Cache/logs:/home/isaac-sim/.nvidia-omniverse/logs:rw",
    "-v", "$Cache/config:/home/isaac-sim/.nvidia-omniverse/config:rw",
    "-v", "$Cache/data:/home/isaac-sim/.local/share/ov/data:rw",
    "-v", "$Cache/pkg:/home/isaac-sim/.local/share/ov/pkg:rw",
    "-v", "${Repo}:/workspace:rw",
    "-w", "/workspace",
    $Image,
    "tail", "-f", "/dev/null"
)

Write-Host "starting container $Name from $Image"
& docker @dockerArgs
if ($LASTEXITCODE -ne 0) { throw "docker run failed" }

# Wait for the entrypoint readiness marker.
$deadline = (Get-Date).AddMinutes($WaitMinutes)
$ready = $false
while ((Get-Date) -lt $deadline) {
    $logs = (& docker logs $Name 2>&1 | Out-String)
    if ($logs -match "GENIESIM_READY") { $ready = $true; break }
    $state = (& docker inspect -f "{{.State.Status}}" $Name 2>$null)
    if ($state -ne "running") { break }
    Start-Sleep -Seconds 5
}

if ($ready) {
    Write-Host "GENIESIM_READY"
    & docker exec -u 1000:1000 -e HOME=/home/isaac-sim $Name nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    exit 0
}

Write-Host "container did not report GENIESIM_READY; last logs:"
& docker logs --tail 80 $Name
exit 1
