# Share the operator console on the internet through a Cloudflare quick tunnel.
#
# The console itself only listens on 127.0.0.1; cloudflared connects to it
# from this machine and gives it a public https address (*.trycloudflare.com,
# a new one every time - no Cloudflare account needed). Nothing else on this
# machine is exposed, and closing this window ends the sharing.
#
# Before sharing: change the admin password, and give classmates their own
# accounts (viewer = watch and run, operator = also control lights).
#
#   1. start the console:   .\deploy_run_all.ps1 -Console   (or: py deploy_run.py --console)
#   2. share it:            powershell -ExecutionPolicy Bypass -File .\console_share.ps1
#   3. send the https://....trycloudflare.com address it prints; Ctrl+C stops sharing
param([int]$Port = 8080)

$cf = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $cf) {
    Write-Host "cloudflared is not installed. Install it once with:" -ForegroundColor Yellow
    Write-Host "    winget install --id Cloudflare.cloudflared"
    Write-Host "then open a new PowerShell window and run this script again."
    exit 1
}

try {
    Invoke-WebRequest -Uri "http://127.0.0.1:$Port/login" -UseBasicParsing -TimeoutSec 5 | Out-Null
} catch {
    Write-Host "The console is not running on port $Port. Start it first:" -ForegroundColor Yellow
    Write-Host "    .\deploy_run_all.ps1 -Console"
    exit 1
}

Write-Host ">> sharing http://127.0.0.1:$Port - look for the https://....trycloudflare.com line below" -ForegroundColor Cyan
Write-Host ">> Ctrl+C or closing this window stops sharing" -ForegroundColor Cyan
& $cf.Source tunnel --url "http://127.0.0.1:$Port"
