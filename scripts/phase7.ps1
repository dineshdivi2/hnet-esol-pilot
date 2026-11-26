[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Prepare','Launch','Status','Download','Evaluate')][string]$Action,
    [ValidatePattern('^[a-z0-9][a-z0-9-]{0,47}$')][string]$RunId = 'chembl36-phase7-01',
    [string]$Full,
    [string]$Classification,
    [string]$DataDir,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$work = Join-Path $repo "phase7-runs/$RunId"
$protocol = Join-Path $work 'protocol.json'
$cache = Join-Path $work 'cache'
$statusFile = Join-Path $cache 'status.json'
$volume = 'original-hnet-smiles-smoke'
$prefix = "phase7/$RunId"
$models = @('learned', 'fixed', 'byte')
if ($Full) { $Full = (Resolve-Path -LiteralPath $Full).Path }
if ($Classification) { $Classification = (Resolve-Path -LiteralPath $Classification).Path }
if ($DataDir) { $DataDir = (Resolve-Path -LiteralPath $DataDir).Path }

function Invoke-Checked {
    param([string[]]$Arguments)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE (see output)." }
}

function Require-Protocol {
    if (-not (Test-Path -LiteralPath $protocol -PathType Leaf)) { throw 'Run Prepare first for this run ID.' }
}

function Download-PhaseFile {
    param([string]$Name)
    Invoke-Checked @('-m','modal','volume','get','--env','main','--force',$volume,"$prefix/$Name",(Join-Path $cache $Name))
}

function Read-PhaseStatus {
    Download-PhaseFile 'status.json' | Out-Host
    $status = Get-Content -Raw -LiteralPath $statusFile | ConvertFrom-Json
    if (Test-Path -LiteralPath $protocol -PathType Leaf) {
        if ($status.protocol_sha256 -ne (Get-FileHash -LiteralPath $protocol -Algorithm SHA256).Hash.ToLowerInvariant()) {
            throw 'Remote status belongs to a different protocol.'
        }
    }
    return $status
}

function Quote-PS([string]$Value) { return "'" + $Value.Replace("'", "''") + "'" }

Push-Location -LiteralPath $repo
try {
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    switch ($Action) {
        'Prepare' {
            if (-not $Full -or -not $Classification) { throw 'Provide -Full and -Classification manifest paths.' }
            if (Test-Path -LiteralPath (Join-Path $work 'launched.json')) { throw 'A launch was already attempted for this run ID.' }
            $argsList = @('-m','hnet_smiles.phase7_data','--config','hnet_smiles/phase7.json',
                          '--full',$Full,'--classification',$Classification,'--output',$protocol)
            if ($DataDir) { $argsList += @('--data-dir',$DataDir) }
            Invoke-Checked $argsList
        }
        'Launch' {
            Require-Protocol
            $marker = Join-Path $work 'launched.json'
            $log = Join-Path $work 'launch.log'
            $manifest = (Get-FileHash -LiteralPath $protocol -Algorithm SHA256).Hash.ToLowerInvariant()
            $pythonPath = (Get-Command $Python -CommandType Application | Select-Object -First 1).Source
            $argsList = @('-m','modal','run','--detach','-e','main','hnet_smiles/phase7_modal.py',
                          '--run-id',$RunId,'--protocol',$protocol)
            $quotedArgs = ($argsList | ForEach-Object { Quote-PS $_ }) -join ' '
            $command = "Set-Location -LiteralPath $(Quote-PS $repo); & $(Quote-PS $pythonPath) $quotedArgs *> $(Quote-PS $log)" + '; exit $LASTEXITCODE'
            $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
            New-Item -ItemType File -Path $marker -ErrorAction Stop | Out-Null
            $process = Start-Process -FilePath (Get-Process -Id $PID).Path -WindowStyle Hidden -ArgumentList @(
                '-NoProfile','-EncodedCommand',$encoded
            ) -PassThru
            @{ run_id=$RunId; pid=$process.Id; protocol_sha256=$manifest; log=$log } |
                ConvertTo-Json | Set-Content -LiteralPath $marker -Encoding UTF8
            Write-Output "Detached launch requested. Read $log for initialization or errors."
        }
        'Status' { Read-PhaseStatus | ConvertTo-Json -Depth 8 }
        'Download' {
            Require-Protocol
            $status = Read-PhaseStatus
            if ($status.status -ne 'complete' -or $status.models_completed -ne $models.Count) {
                throw "Extraction status is '$($status.status)'. Download is available when all three models complete."
            }
            foreach ($model in $models) { Download-PhaseFile "$model.npz" }
        }
        'Evaluate' {
            Require-Protocol
            Invoke-Checked @('-m','hnet_smiles.phase7_eval','--protocol',$protocol,'--cache',$cache,
                             '--output',(Join-Path $work 'report'))
        }
    }
}
finally { Pop-Location }
