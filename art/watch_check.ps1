# Server side of watch.sh: one line "STATE ..." about a job. Params: process regex, log path, done regex, stall minutes.
param([string]$Proc, [string]$Log, [string]$Done, [int]$Stall, [int]$Baseline = 0)
$procs = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match $Proc -and $_.CommandLine -notmatch 'Get-Cim' })
if (-not (Test-Path $Log)) { "STATE no_log procs=$($procs.Count)"; exit }
$age = [int]((Get-Date) - (Get-Item $Log).LastWriteTime).TotalMinutes
$all = @(Get-Content $Log -Encoding UTF8 -ErrorAction SilentlyContinue)
if ($Baseline -lt 0) { "BASE $($all.Count)"; exit }
# only the lines written after the job was started count: the markers of an earlier run in the same log must not end this watch
$text = if ($Baseline -le $all.Count) { $all | Select-Object -Skip $Baseline } else { $all }
$last = ($text | Select-Object -Last 1)
if ($last -and $last.Length -gt 100) { $last = $last.Substring(0, 100) }
if ($text -match $Done) { "STATE done procs=$($procs.Count) age=$age last=$last"; exit }
if ($procs.Count -eq 0 -and $text -match 'Traceback') { "STATE crashed procs=$($procs.Count) age=$age last=$last"; exit }
if ($procs.Count -eq 0) { "STATE dead procs=0 age=$age last=$last"; exit }
if ($age -ge $Stall) { "STATE stalled procs=$($procs.Count) age=$age last=$last"; exit }
"STATE ok procs=$($procs.Count) age=$age last=$last"
