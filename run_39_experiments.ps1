<#
.SYNOPSIS
    Batch runner cho các run mở rộng:
      - GĐ 1-3 gốc (39 runs): seed in {42, 1234, 2024} (Stage: 1, 2, 3, all)
      - Bổ sung 2 seed mới (34 runs): seed in {100, 2025} (Stage: extra1, extra2, extra3, extra)
      -> Tổng cộng cùng 12 run nền cũ = 85 runs (5 seeds: {42, 100, 1234, 2024, 2025})
.EXAMPLE
    # Kiểm tra trước 34 lệnh bổ sung (seed 100 & 2025) mà chưa chạy:
    .\run_39_experiments.ps1 -Stage extra -DryRun

    # Chạy từng giai đoạn cho 2 seed bổ sung (100 & 2025):
    .\run_39_experiments.ps1 -Stage extra1   # 24 runs (FL, SL, SFLV1, SFLV2 @ cut=4)
    .\run_39_experiments.ps1 -Stage extra2   # 8 runs  (SFLV2 @ cut=7, 11)
    .\run_39_experiments.ps1 -Stage extra3   # 2 runs  (SFLV2-ResetAdam @ cut=4, p=0.5)

    # Hoặc chạy trọn gói cả 34 runs bổ sung:
    .\run_39_experiments.ps1 -Stage extra

    # Giữ tương thích ngược 100% với 39 runs cũ:
    .\run_39_experiments.ps1 -Stage all -DryRun
#>

param(
    [ValidateSet("1", "2", "3", "all", "extra1", "extra2", "extra3", "extra")]
    [string]$Stage = "all",
    [int[]]$ExtraSeeds = @(100, 2025),
    [int]$Epochs = 200,
    [int]$BatchSize = 128,
    [switch]$NoResume,
    [switch]$NoPreloadRam,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$PyExe = "..\.venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
    $PyExe = "python"
}

$CommonFlags = @("--epochs", "$Epochs", "--batch_size", "$BatchSize", "--amp")
if (-not $NoPreloadRam) {
    $CommonFlags += @("--preload_ram", "--num_workers", "0")
}
if (-not $NoResume) {
    $CommonFlags += "--resume"
}

$Jobs = @()

# ==============================================================================
# GIAI ĐOẠN 1 (24 runs): FL, SL, SFLV1, SFLV2 x p in {0.0, 0.3, 0.5} x seed in {42, 2024} @ cut=4
# ==============================================================================
if ($Stage -eq "1" -or $Stage -eq "all") {
    foreach ($seed in @(42, 2024)) {
        $outDir = "results\seed_$seed"
        foreach ($p in @("0.0", "0.3", "0.5")) {
            $Jobs += @{
                Label  = "GĐ1 | FL | p=$p | seed=$seed"
                Script = "fl_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "GĐ1 | SL | cut=4 | p=$p | seed=$seed"
                Script = "sl_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "GĐ1 | SFLV1 | cut=4 | p=$p | seed=$seed"
                Script = "sflv1_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "GĐ1 | SFLV2 | cut=4 | p=$p | seed=$seed"
                Script = "sflv2_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
        }
    }
}

# ==============================================================================
# GIAI ĐOẠN 2 (12 runs): SFLV2 x cut in {7, 11} x p in {0.0, 0.5} x seed in {42, 1234, 2024}
# ==============================================================================
if ($Stage -eq "2" -or $Stage -eq "all") {
    foreach ($seed in @(42, 1234, 2024)) {
        $outDir = "results\ablation_cut\seed_$seed"
        foreach ($cut in @(7, 11)) {
            foreach ($p in @("0.0", "0.5")) {
                $Jobs += @{
                    Label  = "GĐ2 | SFLV2 | cut=$cut | p=$p | seed=$seed"
                    Script = "sflv2_mobilenetv2_ham10000.py"
                    Args   = @("--pruning_ratio", $p, "--cut_layer", "$cut", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
                }
            }
        }
    }
}

# ==============================================================================
# GIAI ĐOẠN 3 (3 runs): SFLV2-ResetAdam @ cut=4, p=0.5 x seed in {42, 1234, 2024}
# ==============================================================================
if ($Stage -eq "3" -or $Stage -eq "all") {
    $outDir = "results\ablation_adam"
    foreach ($seed in @(42, 1234, 2024)) {
        $Jobs += @{
            Label  = "GĐ3 | SFLV2-ResetAdam | cut=4 | p=0.5 | seed=$seed"
            Script = "sflv2_mobilenetv2_ham10000.py"
            Args   = @("--pruning_ratio", "0.5", "--cut_layer", "4", "--seed", "$seed", "--reset_server_adam", "--output_dir", $outDir) + $CommonFlags
        }
    }
}

# ==============================================================================
# BỔ SUNG 2 SEED MỚI (34 runs): mặc định ExtraSeeds = @(100, 2025) -> đủ bộ 5 seeds
# ==============================================================================
# EXTRA1 (24 runs): FL, SL, SFLV1, SFLV2 x p in {0.0, 0.3, 0.5} @ cut=4
if ($Stage -eq "extra1" -or $Stage -eq "extra") {
    foreach ($seed in $ExtraSeeds) {
        $outDir = "results\seed_$seed"
        foreach ($p in @("0.0", "0.3", "0.5")) {
            $Jobs += @{
                Label  = "EXTRA1 | FL | p=$p | seed=$seed"
                Script = "fl_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "EXTRA1 | SL | cut=4 | p=$p | seed=$seed"
                Script = "sl_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "EXTRA1 | SFLV1 | cut=4 | p=$p | seed=$seed"
                Script = "sflv1_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
            $Jobs += @{
                Label  = "EXTRA1 | SFLV2 | cut=4 | p=$p | seed=$seed"
                Script = "sflv2_mobilenetv2_ham10000.py"
                Args   = @("--pruning_ratio", $p, "--cut_layer", "4", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
            }
        }
    }
}

# EXTRA2 (8 runs): SFLV2 x cut in {7, 11} x p in {0.0, 0.5}
if ($Stage -eq "extra2" -or $Stage -eq "extra") {
    foreach ($seed in $ExtraSeeds) {
        $outDir = "results\ablation_cut\seed_$seed"
        foreach ($cut in @(7, 11)) {
            foreach ($p in @("0.0", "0.5")) {
                $Jobs += @{
                    Label  = "EXTRA2 | SFLV2 | cut=$cut | p=$p | seed=$seed"
                    Script = "sflv2_mobilenetv2_ham10000.py"
                    Args   = @("--pruning_ratio", $p, "--cut_layer", "$cut", "--seed", "$seed", "--output_dir", $outDir) + $CommonFlags
                }
            }
        }
    }
}

# EXTRA3 (2 runs): SFLV2-ResetAdam @ cut=4, p=0.5
if ($Stage -eq "extra3" -or $Stage -eq "extra") {
    $outDir = "results\ablation_adam"
    foreach ($seed in $ExtraSeeds) {
        $Jobs += @{
            Label  = "EXTRA3 | SFLV2-ResetAdam | cut=4 | p=0.5 | seed=$seed"
            Script = "sflv2_mobilenetv2_ham10000.py"
            Args   = @("--pruning_ratio", "0.5", "--cut_layer", "4", "--seed", "$seed", "--reset_server_adam", "--output_dir", $outDir) + $CommonFlags
        }
    }
}

Write-Host "=============================================================================="
Write-Host " TỔNG SỐ RUN TRONG HÀNG ĐỢI (Stage=$Stage): $($Jobs.Count) runs"
Write-Host " Python: $PyExe | DryRun: $DryRun"
Write-Host "=============================================================================="

$idx = 0
foreach ($job in $Jobs) {
    $idx++
    $cmdLine = "$PyExe $($job.Script) $($job.Args -join ' ')"
    Write-Host "`n[$idx/$($Jobs.Count)] $($job.Label)"
    Write-Host "  CMD: $cmdLine"
    if (-not $DryRun) {
        & $PyExe $job.Script @($job.Args)
        if ($LASTEXITCODE -ne 0) {
            throw "Run [$idx/$($Jobs.Count)] thất bại (EXIT=$LASTEXITCODE): $($job.Label)"
        }
    }
}

Write-Host "`n[DONE] Hoàn tất toàn bộ $($Jobs.Count) runs (Stage=$Stage)!"
