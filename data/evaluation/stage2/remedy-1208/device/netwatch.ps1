param([string]$Out = "$env:TB_HOME/remedy-1208/runs/netwatch", [double]$Hours = 13, [int]$Every = 5)
# Every few seconds, record every TCP connection and UDP endpoint owned by a python/ffmpeg process.
# Classify remote addresses as loopback, link-local/LAN, the Tailscale range or other. No admin needed.
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out "samples.ndjson"
$end = (Get-Date).AddHours($Hours)
function Kind([string]$a) {
  if ($a -match '^(127\.|::1$|0\.0\.0\.0$|::$)') { 'loopback-or-unbound' }
  elseif ($a -match '^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.') { 'tailscale' }
  elseif ($a -match '^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.|fe80:)') { 'lan' }
  else { 'other' }
}
while ((Get-Date) -lt $end) {
  if (Test-Path (Join-Path $Out "STOP")) { break }
  $procs = @{}
  Get-Process python, pythonw, ffmpeg, ffprobe -ErrorAction SilentlyContinue | ForEach-Object { $procs[$_.Id] = $_.ProcessName }
  $rows = @()
  if ($procs.Count -gt 0) {
    Get-NetTCPConnection -ErrorAction SilentlyContinue | Where-Object { $procs.ContainsKey([int]$_.OwningProcess) } | ForEach-Object {
      $rows += [ordered]@{ p = 'tcp'; pid = $_.OwningProcess; name = $procs[[int]$_.OwningProcess]; local = "$($_.LocalAddress):$($_.LocalPort)"; remote = "$($_.RemoteAddress):$($_.RemotePort)"; state = "$($_.State)"; kind = (Kind $_.RemoteAddress) }
    }
    Get-NetUDPEndpoint -ErrorAction SilentlyContinue | Where-Object { $procs.ContainsKey([int]$_.OwningProcess) } | ForEach-Object {
      $rows += [ordered]@{ p = 'udp'; pid = $_.OwningProcess; name = $procs[[int]$_.OwningProcess]; local = "$($_.LocalAddress):$($_.LocalPort)"; kind = (Kind $_.LocalAddress) }
    }
  }
  $rec = [ordered]@{ t = (Get-Date).ToString('o'); nproc = $procs.Count; conns = $rows }
  ($rec | ConvertTo-Json -Compress -Depth 4) | Add-Content -Encoding utf8 $log
  Start-Sleep -Seconds $Every
}
"done $(Get-Date -Format o)" | Set-Content (Join-Path $Out "DONE")
