# Launch the distributed controller with a window per process - the version to
# run in front of an audience. deploy_run.py does the same headless.
#
#   .\deploy_run_all.ps1                      evening, seed 10001, SUMO window
#   .\deploy_run_all.ps1 -RouteIdx 0 -NoGui
#   .\deploy_run_all.ps1 -Console             operator console: log in, pick the
#                                             scenario and start runs from the browser
#
# Each controller gets its own console so the audience can see ten separate
# processes, and closing one is a real failure rather than a simulated one.

param(
    [int]$RouteIdx = 2,
    [int]$Seed = 10001,
    [int]$SimTime = 3600,
    [double]$Realtime = 10,
    [int]$DashboardPort = 8080,
    [switch]$NoGui,
    [switch]$Console
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path "deploy_topology.json")) {
    Write-Host "deploy_topology.json missing - run: py deploy_topology.py" -ForegroundColor Red
    exit 1
}

$topo = Get-Content "deploy_topology.json" | ConvertFrom-Json
$junctions = $topo.agent_order

$bridgeArgs = @("-u", "deploy_bridge.py", "--route-idx", $RouteIdx, "--seed", $Seed,
                "--sim-time", $SimTime, "--realtime", $Realtime,
                "--dashboard-port", $DashboardPort, "--wait-for", $junctions.Count)
if (-not $NoGui) { $bridgeArgs += "--gui" }
if ($Console) { $bridgeArgs += "--console" }

Write-Host ">> starting bridge (owns SUMO + the monitoring view)" -ForegroundColor Cyan
Start-Process -FilePath "py" -ArgumentList $bridgeArgs
Start-Sleep -Seconds 3

Write-Host ">> starting $($junctions.Count) controllers, one process each" -ForegroundColor Cyan
foreach ($tls in $junctions) {
    Start-Process -FilePath "py" -ArgumentList @("-u", "deploy_agent.py", "--tls", $tls)
    Start-Sleep -Milliseconds 250
}

Write-Host ""
if ($Console) {
    Write-Host ">> console: http://127.0.0.1:$DashboardPort  (first login: admin / admin)" -ForegroundColor Green
    Start-Sleep -Seconds 4   # the console reads the network once before it answers
} else {
    Write-Host ">> dashboard: http://127.0.0.1:$DashboardPort" -ForegroundColor Green
}
Write-Host ">> each controller has its own window and its own pid - check Task Manager"
Write-Host ">> use the dashboard's kill button, or close a controller's window, to"
Write-Host "   drop that junction to the fixed-time fallback"
Start-Process "http://127.0.0.1:$DashboardPort"
