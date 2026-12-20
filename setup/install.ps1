# AI Combat: установка всего, что нужно игре и генерации бойцов.
# Запускается из install.bat. Можно запускать повторно: всё уже скачанное пропускается, оборванные загрузки докачиваются.
param([switch]$GameOnly)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
$Downloads = Join-Path $PSScriptRoot "_downloads"
$Comfy = Join-Path $Root "ComfyUI_windows_portable"
$Py = Join-Path $Comfy "python_embeded\python.exe"
$Models = Join-Path $Comfy "ComfyUI\models"
$Forge = Join-Path $Root "sprite_forge"
$Curl = Join-Path $env:SystemRoot "System32\curl.exe"
$Tar = Join-Path $env:SystemRoot "System32\tar.exe"
New-Item -ItemType Directory -Force $Downloads | Out-Null

$COMFY_URL = "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.27.0/ComfyUI_windows_portable_nvidia.7z"
$SEVENZIP_URL = "https://www.7-zip.org/a/7zr.exe"
$HF = "https://huggingface.co"
$NODES = @(
    @{ Name = "ComfyUI_IPAdapter_plus"; Url = "https://codeload.github.com/cubiq/ComfyUI_IPAdapter_plus/zip/a0f451a5113cf9becb0847b92884cb10cbdec0ef" },
    @{ Name = "ComfyUI_InstantID"; Url = "https://codeload.github.com/cubiq/ComfyUI_InstantID/zip/refs/heads/main" }
)
# готовые файлы: куда положить <- откуда
$FILES = @(
    @("$Models\ipadapter\ip-adapter-plus_sdxl_vit-h.safetensors", "$HF/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors"),
    @("$Models\instantid\ip-adapter.bin", "$HF/InstantX/InstantID/resolve/main/ip-adapter.bin"),
    @("$Models\loras\pixel-art-xl.safetensors", "$HF/nerijs/pixel-art-xl/resolve/main/pixel-art-xl.safetensors"),
    @("$Models\background_removal\birefnet.safetensors", "$HF/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors"),
    @("$Forge\cv_models\dwpose\yolox_l.onnx", "$HF/yzd-v/DWPose/resolve/main/yolox_l.onnx"),
    @("$Forge\cv_models\dwpose\dw-ll_ucoco_384.onnx", "$HF/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx")
)
foreach ($f in "1k3d68", "2d106det", "genderage", "glintr100", "scrfd_10g_bnkps") {
    $FILES += , @("$Models\insightface\models\antelopev2\$f.onnx", "$HF/DIAMONIK7777/antelopev2/resolve/main/$f.onnx")
}
foreach ($v in @("ru/ru_RU/denis/medium/ru_RU-denis-medium", "ru/ru_RU/irina/medium/ru_RU-irina-medium",
                 "en/en_US/amy/medium/en_US-amy-medium", "en/en_US/joe/medium/en_US-joe-medium")) {
    $name = Split-Path -Leaf $v
    foreach ($ext in ".onnx", ".onnx.json") {
        $FILES += , @("$Forge\tts_voices\$name$ext", "$HF/rhasspy/piper-voices/resolve/main/$v$ext")
    }
}
# облегчённые копии (lite_weights.py): куда <- откуда, режим. Исходник удаляется после пересборки.
$LITE = @(
    @("$Models\checkpoints\sd_xl_base_1.0_fp8.safetensors", "$HF/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors", "unet"),
    @("$Models\controlnet\xinsir-depth-sdxl_fp8.safetensors", "$HF/xinsir/controlnet-depth-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors", "cn"),
    @("$Models\controlnet\xinsir-openpose-sdxl_fp8.safetensors", "$HF/xinsir/controlnet-openpose-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors", "cn"),
    @("$Models\controlnet\instantid-controlnet_fp8.safetensors", "$HF/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors", "cn"),
    @("$Models\clip_vision\CLIP-ViT-H-14-fp16.safetensors", "$HF/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors", "fp16")
)
$OLLAMA_MODELS = @("qwen2.5:7b-instruct", "qwen2.5vl:3b")

function Step($text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host ""; Write-Host "ОШИБКА: $text" -ForegroundColor Red; exit 1 }

function Get-File($url, $dest) {
    # Докачивает в <dest>.part (curl -C -), до 20 попыток: большие файлы обрываются, начинать заново не нужно.
    if (Test-Path $dest) { return }
    $ErrorActionPreference = "Continue"   # прогресс curl идёт в stderr: это не ошибка, ошибку видно по коду выхода
    New-Item -ItemType Directory -Force (Split-Path -Parent $dest) | Out-Null
    $part = "$dest.part"
    Write-Host "    $(Split-Path -Leaf $dest)"
    for ($i = 1; $i -le 20; $i++) {
        & $Curl -L --fail --progress-bar --connect-timeout 30 --speed-limit 1024 --speed-time 60 -C - -o $part $url
        if ($LASTEXITCODE -eq 0) { Move-Item -Force $part $dest; return }
        if ($LASTEXITCODE -eq 22 -and (Test-Path $part)) { Remove-Item -Force $part }   # сервер не принял докачку: заново
        Write-Host "    загрузка прервалась (код $LASTEXITCODE), попытка $($i + 1) из 20..." -ForegroundColor Yellow
        Start-Sleep -Seconds 5
    }
    Fail "не удалось скачать $url. Проверь интернет и запусти install.bat ещё раз (скачанное не пропадёт)."
}

function Invoke-Py {
    $ErrorActionPreference = "Continue"
    & $Py @args
    if ($LASTEXITCODE -ne 0) { Fail "команда Python завершилась с ошибкой: $args" }
}

# ------------------------------------------------------------------ проверки
Step "Проверка компьютера"
if (-not [Environment]::Is64BitOperatingSystem) { Fail "нужна 64-битная Windows 10 или 11." }
if (-not (Test-Path $Curl) -or -not (Test-Path $Tar)) { Fail "в системе нет curl.exe или tar.exe (нужна Windows 10 версии 1803 или новее)." }
$nvidia = $null
try { $nvidia = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1) } catch { }
if ($nvidia) {
    Write-Host "    Видеокарта: $nvidia"
} else {
    Write-Host "    Видеокарта NVIDIA не найдена." -ForegroundColor Yellow
    Write-Host "    Играть готовыми бойцами можно, но создавать новых нельзя: для этого нужна NVIDIA от 6 ГБ видеопамяти." -ForegroundColor Yellow
    $GameOnly = $true
}
$drive = (Get-Item $Root).PSDrive
# сколько ещё займёт: ComfyUI с Python ~8 ГБ, нейросети ~20 ГБ (и временные исходники для облегчения): уже скачанное не считается
$needGb = 2
if (-not (Test-Path $Py)) { $needGb += 8 }
if (-not $GameOnly -and -not (Test-Path $LITE[0][0])) { $needGb += 35 }
$freeGb = [math]::Floor($drive.Free / 1GB)
Write-Host "    Свободно на диске $($drive.Name): $freeGb ГБ (нужно ещё около $needGb ГБ, плюс ~8 ГБ на диске C для языковых моделей)"
if ($freeGb -lt $needGb) { Fail "мало места на диске $($drive.Name): нужно около $needGb ГБ." }

# ------------------------------------------------------------------ Python и ComfyUI
if (-not (Test-Path $Py)) {
    Step "ComfyUI и Python (2 ГБ)"
    $sevenZip = Join-Path $Downloads "7zr.exe"
    Get-File $SEVENZIP_URL $sevenZip
    $archive = Join-Path $Downloads "ComfyUI_windows_portable_nvidia.7z"
    Get-File $COMFY_URL $archive
    Write-Host "    распаковка..."
    $unpack = Join-Path $Downloads "unpack"
    if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
    $ErrorActionPreference = "Continue"
    & $sevenZip x $archive "-o$unpack" -y | Out-Null
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) { Fail "не удалось распаковать ComfyUI. Удали папку setup\_downloads и запусти install.bat ещё раз." }
    $top = Get-ChildItem $unpack -Directory | Select-Object -First 1
    # robocopy /MOVE сливает с уже существующей папкой (например, с моделями от прошлой установки)
    robocopy $top.FullName $Comfy /E /MOVE /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail "не удалось перенести ComfyUI в $Comfy" }
    Remove-Item -Recurse -Force $unpack
    Remove-Item -Force $archive
}

Step "Библиотеки Python"
Invoke-Py -m pip install --disable-pip-version-check --no-warn-script-location -q -r (Join-Path $PSScriptRoot "requirements.txt")

if (-not $GameOnly) {
    Step "Узлы ComfyUI"
    foreach ($node in $NODES) {
        $dir = Join-Path $Comfy "ComfyUI\custom_nodes\$($node.Name)"
        if (Test-Path (Join-Path $dir "__init__.py")) { continue }
        $zip = Join-Path $Downloads "$($node.Name).zip"
        Get-File $node.Url $zip
        $unpack = Join-Path $Downloads "node_unpack"
        if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
        New-Item -ItemType Directory $unpack | Out-Null
        & $Tar -xf $zip -C $unpack
        if ($LASTEXITCODE -ne 0) { Fail "не удалось распаковать $zip" }
        if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
        Move-Item (Get-ChildItem $unpack -Directory | Select-Object -First 1).FullName $dir
        Remove-Item -Recurse -Force $unpack
        Remove-Item -Force $zip
    }

    Step "Нейросети для рисования (около 20 ГБ, это самая долгая часть)"
    foreach ($f in $FILES) { Get-File $f[1] $f[0] }
    foreach ($l in $LITE) {
        $dst, $url, $mode = $l
        if (Test-Path $dst) { continue }
        $src = Join-Path $Downloads ((Split-Path -Leaf $dst) + ".orig")
        Get-File $url $src
        Write-Host "    облегчаю $(Split-Path -Leaf $dst)..."
        New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
        Invoke-Py (Join-Path $Forge "lite_weights.py") $src "$dst.tmp" $mode
        Move-Item -Force "$dst.tmp" $dst
        Remove-Item -Force $src
    }

    # -------------------------------------------------------------- SearXNG
    Step "SearXNG (поиск фото персонажей)"
    if (-not (Test-Path (Join-Path $Root "searxng_app\searx\webapp.py"))) {
        # в git его нет (это чужой код), он приходит в архиве релиза; без него фото ищутся в Википедии и Openverse
        Write-Host "    Нет папки searxng_app: пропускаю. Фото будут искаться хуже, лучше ставить из архива релиза." -ForegroundColor Yellow
    } else {
    $sx = Join-Path $Root "searxng_py"
    $sxPy = Join-Path $sx "python.exe"
    if (-not (Test-Path $sxPy)) {
        $zip = Join-Path $Downloads "python-3.12.10-embed-amd64.zip"
        Get-File "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" $zip
        New-Item -ItemType Directory -Force $sx | Out-Null
        & $Tar -xf $zip -C $sx
        if ($LASTEXITCODE -ne 0) { Fail "не удалось распаковать Python для SearXNG" }
        # встраиваемый Python видит только пути из ._pth: включаем site-packages и код SearXNG
        $pth = Get-ChildItem $sx -Filter "python*._pth" | Select-Object -First 1
        $lines = (Get-Content $pth.FullName) -replace "^#\s*import site", "import site"
        Set-Content -Encoding ASCII $pth.FullName ($lines + "..\searxng_app")
        Remove-Item -Force $zip
    }
    $ErrorActionPreference = "Continue"
    & $sxPy -c "import pip" 2>$null
    $hasPip = $LASTEXITCODE -eq 0
    $ErrorActionPreference = "Stop"
    if (-not $hasPip) {
        $getPip = Join-Path $Downloads "get-pip.py"
        Get-File "https://bootstrap.pypa.io/get-pip.py" $getPip
        $ErrorActionPreference = "Continue"
        & $sxPy $getPip --no-warn-script-location -q
        if ($LASTEXITCODE -ne 0) { Fail "не удалось поставить pip для SearXNG" }
        $ErrorActionPreference = "Stop"
        Remove-Item -Force $getPip
    }
    $ErrorActionPreference = "Continue"
    & $sxPy -m pip install --disable-pip-version-check --no-warn-script-location -q -r (Join-Path $PSScriptRoot "searxng_requirements.txt")
    if ($LASTEXITCODE -ne 0) { Fail "не удалось поставить библиотеки SearXNG" }
    Copy-Item -Force (Join-Path $PSScriptRoot "searxng_pwd.py") (Join-Path $sx "pwd.py")   # Unix-модуль, который SearXNG импортирует
    $env:SEARXNG_SETTINGS_PATH = Join-Path $Root "searxng_cfg\settings.yml"
    & $sxPy -c "import searx.webapp; print('    SearXNG: ок')"
    if ($LASTEXITCODE -ne 0) { Fail "SearXNG не запускается" }
    $ErrorActionPreference = "Stop"
    }

    # -------------------------------------------------------------- Ollama
    Step "Ollama (языковые модели)"
    $ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (-not (Test-Path $ollama)) {
        $cmd = Get-Command ollama -ErrorAction SilentlyContinue
        if ($cmd) { $ollama = $cmd.Source }
    }
    if (-not (Test-Path $ollama)) {
        $setup = Join-Path $Downloads "OllamaSetup.exe"
        Get-File "https://ollama.com/download/OllamaSetup.exe" $setup
        Write-Host "    установка Ollama..."
        Start-Process -Wait $setup -ArgumentList "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"
        Remove-Item -Force $setup
        if (-not (Test-Path $ollama)) { Fail "Ollama не установилась. Поставь её вручную с https://ollama.com и запусти install.bat ещё раз." }
    }
    function Test-Ollama { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:11434/api/tags" | Out-Null; $true } catch { $false } }
    if (-not (Test-Ollama)) {
        Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
        for ($i = 0; $i -lt 60 -and -not (Test-Ollama); $i++) { Start-Sleep 1 }
        if (-not (Test-Ollama)) { Fail "Ollama не запускается." }
    }
    $ErrorActionPreference = "Continue"
    foreach ($m in $OLLAMA_MODELS) {
        Write-Host "    $m"
        for ($i = 1; $i -le 10; $i++) {
            & $ollama pull $m
            if ($LASTEXITCODE -eq 0) { break }
            if ($i -eq 10) { Fail "не удалось скачать модель $m." }
            Write-Host "    загрузка прервалась, попытка $($i + 1) из 10..." -ForegroundColor Yellow
            Start-Sleep 5
        }
    }
    $ErrorActionPreference = "Stop"
}

# ------------------------------------------------------------------ проверка и ярлык
Step "Проверка"
Invoke-Py -c "import pygame, pymunk, numpy, scipy, cv2; print('    игра: ок')"
if (-not $GameOnly) {
    Invoke-Py -c "import torch, insightface, onnxruntime, safetensors; assert torch.cuda.is_available(), 'CUDA не видна'; print('    генерация: ок,', torch.cuda.get_device_name(0))"
}

$shortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "AI Combat.lnk"
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($shortcut)
$lnk.TargetPath = Join-Path $Root "play.bat"
$lnk.WorkingDirectory = $Root
$lnk.Save()

Write-Host ""
Write-Host "Готово! Запускай игру ярлыком «AI Combat» на рабочем столе или файлом play.bat." -ForegroundColor Green
if ($GameOnly) { Write-Host "Создание новых бойцов недоступно (нет видеокарты NVIDIA)." -ForegroundColor Yellow }
