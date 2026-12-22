param(
    [int]$Epochs = 6,
    [int]$Minutes = 30,
    [string]$Device = 'gpu:0',
    [switch]$PrepareOnly
)

# Experimental preset retained for reproducibility. The subsequent full run
# 20261203_135336_96f8e7 collapsed after three epochs; not a validated improvement.
# No test inspection, export, model replacement or application version change.
& (Join-Path $PSScriptRoot 'train_all.ps1') -Epochs $Epochs -Minutes $Minutes -Device $Device `
    -LearningRate 0.000001 -BlankWeight 0 -FreezeBatchNorm -ValidationOnly -PrepareOnly:$PrepareOnly
