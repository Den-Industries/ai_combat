# Собирает папку для друга: dist\AI_Combat (код, готовые бойцы, арены, установщик) и архив dist\AI_Combat.zip.
# Ни нейросетей, ни Python в ней нет: их скачивает install.bat на месте.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Dist = Join-Path $Root "dist"
$Out = Join-Path $Dist "AI_Combat"
$Forge = Join-Path $Root "sprite_forge"

if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force "$Out\setup", "$Out\sprite_forge\characters", "$Out\sprite_forge\cv_models" | Out-Null

Copy-Item "$Root\install.bat", "$Root\play.bat", "$PSScriptRoot\README_RU.txt" $Out
Copy-Item "$PSScriptRoot\install.ps1", "$PSScriptRoot\requirements.txt", "$PSScriptRoot\searxng_requirements.txt", "$PSScriptRoot\searxng_pwd.py" "$Out\setup"

# SearXNG (поиск фото): код и настройки, его Python ставит install.bat
Copy-Item "$Root\searxng_start.bat" $Out
robocopy "$Root\searxng_app" "$Out\searxng_app" /E /XD __pycache__ .git tests docs client utils container /NFL /NDL /NJH /NJS /NP | Out-Null
robocopy "$Root\searxng_cfg" "$Out\searxng_cfg" /E /NFL /NDL /NJH /NJS /NP | Out-Null

# код и данные игры
Get-ChildItem $Forge -File | Where-Object { $_.Extension -in ".py", ".json", ".md" } | Copy-Item -Destination "$Out\sprite_forge"
foreach ($dir in "sfx", "sound_generator", "arenas") {
    robocopy "$Forge\$dir" "$Out\sprite_forge\$dir" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
}
Copy-Item "$Forge\cv_models\haarcascade_frontalface_default.xml" "$Out\sprite_forge\cv_models"

# готовые бойцы, без промежуточных кадров, GIF и журналов
$count = 0
foreach ($c in Get-ChildItem "$Forge\characters" -Directory) {
    if (-not (Test-Path "$($c.FullName)\character_package.json")) { continue }
    robocopy $c.FullName "$Out\sprite_forge\characters\$($c.Name)" /E /XD frames demo __pycache__ /XF _forge_log.txt _batch.json /NFL /NDL /NJH /NJS /NP | Out-Null
    $count++
}

$zip = Join-Path $Dist "AI_Combat.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
& "$env:SystemRoot\System32\tar.exe" -a -cf $zip -C $Dist AI_Combat
if ($LASTEXITCODE -ne 0) { throw "не удалось собрать архив" }
$size = [math]::Round((Get-Item $zip).Length / 1MB)
Write-Host "Готово: $zip ($size МБ, бойцов: $count)" -ForegroundColor Green
