param(
    [int]$Epochs = 6,
    [int]$Minutes = 30,
    [string]$Device = 'gpu:0',
    [double]$LearningRate = 0.00001,
    [double]$BlankWeight = 1.0,
    [switch]$FreezeBatchNorm,
    [switch]$ValidationOnly,
    [int]$MaxSteps = 0,
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
if ($Epochs -lt 1 -or $Minutes -lt 1) { throw 'Epochs and Minutes must be positive.' }
if ($LearningRate -le 0 -or $BlankWeight -lt 0 -or $BlankWeight -gt 1 -or $MaxSteps -lt 0) { throw 'Invalid learning rate, blank weight or step limit.' }
if ($MaxSteps -gt 0 -and -not $ValidationOnly) { throw 'Use -ValidationOnly with -MaxSteps for diagnostics.' }
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Push-Location -LiteralPath $ProjectRoot
try {
    $AppPython = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
    $TrainingPython = Join-Path $ProjectRoot 'build/ocr_training_env/Scripts/python.exe'
    $ExportPython = Join-Path $ProjectRoot 'build/ocr_export_env/Scripts/python.exe'
    $Pretrained = Join-Path $ProjectRoot 'build/ocr_training_assets/cyrillic_PP-OCRv5_mobile_rec_pretrained.pdparams'
    $Required = @($AppPython, $TrainingPython, $Pretrained, 'build/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt')
    if (-not $PrepareOnly) { $Required += $ExportPython }
    foreach ($Item in $Required) {
        if (-not (Test-Path -LiteralPath $Item -PathType Leaf)) { throw "Required file missing: $Item" }
    }
    $RunName = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0, 6)
    $RunRoot = Join-Path $ProjectRoot ('data/processed/neural_runs/' + $RunName)
    New-Item -ItemType Directory -Path $RunRoot | Out-Null
    $Log = Join-Path $RunRoot 'run.log'
    $Data = Join-Path $RunRoot 'dataset'
    $Weights = Join-Path $RunRoot 'weights'
    $Export = Join-Path $RunRoot 'export'
    $Comparison = Join-Path $RunRoot 'comparison'
    function Invoke-Step([string]$Python, [string[]]$Arguments) {
        & $Python @Arguments | Tee-Object -FilePath $Log -Append
        if ($LASTEXITCODE -ne 0) { throw "Python step failed with exit code $LASTEXITCODE. Log: $Log" }
    }
    Write-Host "Run folder: $RunRoot"
    Invoke-Step $AppPython @('-X', 'utf8', 'scripts/training/prepare_neural_recognizer.py', '--output', $Data)
    $TrainingArguments = @('-u', '-X', 'utf8', 'scripts/training/finetune_neural_recognizer.py',
        '--data', $Data, '--pretrained', $Pretrained, '--output', $Weights,
        '--epochs', "$Epochs", '--minutes', "$Minutes", '--device', $Device, '--cpu-threads', '1',
        '--learning-rate', $LearningRate.ToString([Globalization.CultureInfo]::InvariantCulture),
        '--blank-weight', $BlankWeight.ToString([Globalization.CultureInfo]::InvariantCulture), '--max-steps', "$MaxSteps")
    if ($FreezeBatchNorm) { $TrainingArguments += '--freeze-batch-norm' }
    if ($ValidationOnly) { $TrainingArguments += '--validation-only' }
    Invoke-Step $TrainingPython ($TrainingArguments + @('--check-only'))
    if ($PrepareOnly) {
        Write-Host "Data checks passed. Training was not started. Dataset: $Data"
        exit 0
    }
    $Baseline = Join-Path $RunRoot 'baseline.onnx'
    Copy-Item -LiteralPath 'src/oge_checker/models/cyrillic_PP-OCRv5_rec_mobile.onnx' -Destination $Baseline
    Invoke-Step $TrainingPython $TrainingArguments
    if ($ValidationOnly) {
        Write-Host "Validation-only experiment finished. Test was not inspected; no export or deployment. Report: $Weights/report.json"
        exit 0
    }
    $Checkpoint = Join-Path $Weights 'best.pdparams'
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        Write-Host "No validation improvement. See $Weights/report.json. App model unchanged."
        exit 0
    }
    Invoke-Step $ExportPython @('-X', 'utf8', 'scripts/training/export_neural_recognizer.py',
        '--checkpoint', $Checkpoint, '--output', $Export)
    Invoke-Step $AppPython @('-u', '-X', 'utf8', 'scripts/training/evaluate_neural_pipeline.py',
        '--dataset', (Join-Path $Data 'annotations_snapshot.jsonl'), '--image-root', 'data/processed/handwriting',
        '--candidate', (Join-Path $Export 'recognizer.onnx'), '--baseline-model', $Baseline, '--output', $Comparison)
    Write-Host "Finished. Pipeline comparison: $Comparison/comparison.json"
    Write-Host 'The current application model has not been replaced.'
}
finally {
    Pop-Location
}
