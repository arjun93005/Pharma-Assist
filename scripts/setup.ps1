# Sets up, checks and starts the project on Windows. Everything shown is also saved in setup.log.
# Written for Windows PowerShell 5.1, which every Windows PC has.
param([switch]$SkipDocker)

$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Log = Join-Path $Root "setup.log"
$TestPort = 8010
$Results = [ordered]@{}
$env:WSL_UTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Content -Path $Log -Encoding UTF8 -Value "Setup started $(Get-Date -Format s)"

function Say([string]$Text, [string]$Color = "Gray") {
    Write-Host $Text -ForegroundColor $Color
    Add-Content -Path $Log -Encoding UTF8 -Value $Text
}

function Stage([string]$Text) { Say "`n=== $Text ===" "Cyan" }

function Finish([string]$Message, [int]$Code) {
    Stage "Summary"
    foreach ($name in $Results.Keys) {
        $color = if ($Results[$name] -like "OK*") { "Green" } else { "Yellow" }
        Say ("{0,-22} {1}" -f $name, $Results[$name]) $color
    }
    Say "`n$Message" "White"
    exit $Code
}

function Stop-Setup([string]$Name, [string]$Message) {
    $Results[$Name] = "NEEDS ATTENTION"
    Finish $Message 1
}

# Runs a program, shows and logs its output, and returns whether it succeeded.
function Invoke-Logged([string]$Program, [string[]]$Arguments) {
    Say "> $Program $($Arguments -join ' ')" "DarkGray"
    & $Program @Arguments 2>&1 | ForEach-Object { Say "$_" }
    $script:Succeeded = $LASTEXITCODE -eq 0
}

function Test-Tool([string]$Name) { [bool](Get-Command $Name -ErrorAction SilentlyContinue) }

function Update-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
        [Environment]::GetEnvironmentVariable("Path", "User")
}

# Waits for the app to report that it is healthy.
function Wait-App([int]$Port, [int]$Seconds, $Process) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) { return $null }
        try { return Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5 } catch { }
        Start-Sleep -Seconds 3
    }
    return $null
}

function Send-Json([string]$Url, $Body) {
    $json = $Body | ConvertTo-Json -Compress
    Invoke-RestMethod $Url -Method Post -ContentType "application/json" -Body $json -TimeoutSec 120
}

# Asks one question and checks that the answer contains the expected text.
function Test-Question([int]$Port, [string]$Question, [string]$Expected) {
    Say "Question: $Question"
    try {
        $reply = Send-Json "http://127.0.0.1:$Port/v1/ask" @{ question = $Question; use_cache = $false }
        Say "Answer:   $($reply.answer)"
        Say "Status:   $($reply.status), $($reply.latency_ms) ms"
        return ($reply.answer -match $Expected)
    } catch {
        Say "Failed:   $($_.Exception.Message) $($_.ErrorDetails.Message)" "Yellow"
        return $false
    }
}

# Runs one investigation and checks that it stops to wait for a person.
function Test-Investigation([int]$Port) {
    $url = "http://127.0.0.1:$Port/v1/investigations"
    Say "Investigating: Can metformin cause lactic acidosis? This can take a few minutes."
    try {
        $case = Send-Json $url @{ question = "Can metformin cause lactic acidosis?" }
        $deadline = (Get-Date).AddMinutes(6)
        do {
            Start-Sleep -Seconds 4
            $case = Invoke-RestMethod "$url/$($case.id)" -TimeoutSec 20
        } while ($case.status -eq "running" -and (Get-Date) -lt $deadline)
        $case.steps | ForEach-Object { Say "  - $_" }
        Say "Status: $($case.status). Verdict: $($case.verdict) $($case.message)"
        return ($case.status -eq "waiting" -and $case.verdict -eq "known risk")
    } catch {
        Say "Failed:   $($_.Exception.Message) $($_.ErrorDetails.Message)" "Yellow"
        return $false
    }
}

function Test-Engine {
    & docker info *> $null
    return $LASTEXITCODE -eq 0
}

# ---------------------------------------------------------------------------------------------
Stage "1. Tools"
foreach ($tool in "uv", "git", "wsl", "docker") {
    if (Test-Tool $tool) { Invoke-Logged $tool @("--version") } else { Say "$tool is not installed" "Yellow" }
}
if (-not (Test-Tool "uv")) {
    Stop-Setup "uv" "Install uv from https://docs.astral.sh/uv/ and run this file again."
}
if (-not (Test-Path ".env") -or -not (Select-String -Path ".env" -Pattern "^\s*GROQ_API_KEY\s*=\s*\S+" -Quiet)) {
    Stop-Setup "Groq key" "Add your key to the .env file as GROQ_API_KEY=your-key, then run this file again."
}
$Results["Tools and key"] = "OK"

# ---------------------------------------------------------------------------------------------
Stage "2. Python packages"
Invoke-Logged "uv" @("sync")
if (-not $Succeeded) {
    Stop-Setup "Packages" "The packages did not install. Close any window running the app and try again."
}
$Results["Packages"] = "OK"

Stage "3. Tests"
Invoke-Logged "uv" @("run", "pytest")
$Results["Tests"] = if ($Succeeded) { "OK" } else { "SOME FAILED" }

# ---------------------------------------------------------------------------------------------
Stage "4. The app with the real model"
Say "The first start downloads a small search model, so this can take a few minutes."
$serverLog = Join-Path ([IO.Path]::GetTempPath()) "pharma-assist-server.log"
$python = (& uv run python -c "import sys; print(sys.executable)") | Select-Object -Last 1
$server = Start-Process $python -PassThru -NoNewWindow -RedirectStandardError $serverLog `
    -RedirectStandardOutput "$serverLog.out" `
    -ArgumentList "-m", "pharma_assist.cli", "serve", "--port", "$TestPort"
$null = $server.Handle # keeps the exit state readable in PowerShell 5.1
$appWorks = $false
try {
    $health = Wait-App $TestPort 600 $server
    if ($health) {
        Say "The app started with $($health.chunks) document chunks."
        $documents = Test-Question $TestPort "What is the maximum dose of Velortin?" "2\s*mg"
        $sales = Test-Question $TestPort "Which region had the highest Dermovair net sales in 2025?" "East"
        $investigation = Test-Investigation $TestPort
        $Results["Investigation"] = if ($investigation) { "OK" } else { "FAILED" }
        $appWorks = $documents -and $sales -and $investigation
        $Results["Document question"] = if ($documents) { "OK" } else { "FAILED" }
        $Results["Sales question"] = if ($sales) { "OK" } else { "FAILED" }
    } else {
        $Results["App"] = "DID NOT START"
    }
} finally {
    # The server starts a helper process, so on Windows the whole process tree is stopped.
    if (Test-Tool "taskkill") { & taskkill /PID $server.Id /T /F *> $null }
    elseif (-not $server.HasExited) { Stop-Process -Id $server.Id -Force }
    $server.WaitForExit(10000) | Out-Null
    if (-not $appWorks) {
        Say "Last lines from the server:" "Yellow"
        Get-Content $serverLog -Tail 40 -ErrorAction SilentlyContinue | ForEach-Object { Say $_ }
    }
}
if (-not $health -or -not $documents) {
    Finish "The app has to work here before Docker is worth trying. The details are in setup.log." 1
}
if ($SkipDocker) { Finish "Docker was skipped. Start the app with: uv run pharma-assist serve" 0 }

# ---------------------------------------------------------------------------------------------
Stage "5. Docker"
if (-not (Test-Tool "docker")) {
    Say "Docker Desktop is needed for this part. It is free for personal and educational use."
    $answer = Read-Host "Install Docker Desktop now? Type y for yes"
    if ($answer -ne "y") { Stop-Setup "Docker" "Skipped. The app also runs without Docker: uv run pharma-assist serve" }
    # winget shows its own licence questions, so its output is not redirected.
    & winget install --exact --id Docker.DockerDesktop --source winget
    Update-Path
    if (-not (Test-Tool "docker")) {
        Stop-Setup "Docker" "Restart your PC, open Docker Desktop once, accept its terms, then run this file again."
    }
}
if (-not (Test-Engine)) {
    $desktop = @("$env:ProgramFiles\Docker\Docker\Docker Desktop.exe",
        "$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe") | Where-Object { Test-Path $_ } |
        Select-Object -First 1
    if ($desktop) { Start-Process $desktop }
    Say "Waiting up to 5 minutes for Docker. If its window asks you to accept the terms, please do."
    $deadline = (Get-Date).AddMinutes(5)
    while (-not (Test-Engine) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5 }
}
if (-not (Test-Engine)) {
    Invoke-Logged "docker" @("version")
    Stop-Setup "Docker" "Docker is installed but not running. Open Docker Desktop, fix what it shows (often: restart the PC), then run this file again."
}
$Results["Docker"] = "OK"

Stage "6. The full project in Docker"
$ours = & docker compose ps --quiet api
if (-not $ours -and (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) {
    Stop-Setup "Containers" "Another program uses port 8000. Close it (perhaps the app in another window) and run this file again."
}
Say "The first build downloads a lot, so it can take a long time."
Invoke-Logged "docker" @("compose", "--progress", "plain", "up", "--build", "--detach")
$health = if ($Succeeded) { Wait-App 8000 600 $null } else { $null }
Invoke-Logged "docker" @("compose", "ps", "--all")
if (-not $health) {
    Invoke-Logged "docker" @("compose", "logs", "--tail", "40")
    Stop-Setup "Containers" "The containers did not start. The details are in setup.log."
}
Say "Connected tools: $($health.tools -join ', ')"
$Results["Containers"] = "OK"
$Results["FDA tools"] = if ($health.tools -contains "get_drug_label") { "OK" } else { "NOT CONNECTED" }

Stage "7. Background queue"
$jobState = "no reply"
try {
    $report = "A nurse reported that a 54-year-old man had severe nausea two days after starting Velortin."
    $job = Send-Json "http://127.0.0.1:8000/v1/extract/jobs" @{ text = $report }
    $deadline = (Get-Date).AddSeconds(120)
    do {
        Start-Sleep -Seconds 3
        $job = Invoke-RestMethod "http://127.0.0.1:8000/v1/extract/jobs/$($job.job_id)" -TimeoutSec 10
    } while ($job.status -eq "queued" -and (Get-Date) -lt $deadline)
    $jobState = $job.status
    Say ($job | ConvertTo-Json -Depth 6)
} catch { Say "Failed: $($_.Exception.Message)" "Yellow" }
if ($jobState -ne "done") { Invoke-Logged "docker" @("compose", "logs", "--tail", "40", "worker") }
$Results["Background queue"] = if ($jobState -eq "done") { "OK" } else { "FAILED ($jobState)" }

Stage "8. PySpark job"
Invoke-Logged "docker" @("compose", "--progress", "plain", "run", "--rm", "--build", "spark")
$Results["PySpark job"] = if ($Succeeded) { "OK" } else { "FAILED" }

Start-Process "http://localhost:8000"
Finish "The app is running at http://localhost:8000. To stop it: docker compose down" 0
