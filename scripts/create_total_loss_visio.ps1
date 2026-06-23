$ErrorActionPreference = "Stop"

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$outDir = Join-Path $root "figures"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$outVsdx = Join-Path $outDir "ABCGS_total_loss_formula_visio.vsdx"
$preview1 = Join-Path $outDir "ABCGS_total_loss_formula_page1.png"
$preview2 = Join-Path $outDir "ABCGS_total_loss_formula_page2.png"

function Set-FormulaU {
    param($Shape, [string]$Cell, [string]$Formula)
    if ($Shape.CellExistsU($Cell, 0) -ne 0) {
        $Shape.CellsU($Cell).FormulaU = $Formula
    }
}

function Add-Box {
    param(
        $Page,
        [double]$X1,
        [double]$Y1,
        [double]$X2,
        [double]$Y2,
        [string]$Label,
        [string]$Fill,
        [string]$Line,
        [double]$FontSize = 9,
        [bool]$Bold = $false,
        [string]$TextColor = "RGB(38,52,61)",
        [double]$Rounding = 0.10
    )
    $shape = $Page.DrawRectangle($X1, $Y1, $X2, $Y2)
    $shape.Text = $Label
    Set-FormulaU $shape "FillForegnd" $Fill
    Set-FormulaU $shape "FillPattern" "1"
    Set-FormulaU $shape "LineColor" $Line
    Set-FormulaU $shape "LineWeight" "1.2 pt"
    Set-FormulaU $shape "Rounding" "$Rounding in"
    Set-FormulaU $shape "Char.Size" "$FontSize pt"
    Set-FormulaU $shape "Char.Color" $TextColor
    Set-FormulaU $shape "Char.Style" ($(if ($Bold) { "1" } else { "0" }))
    Set-FormulaU $shape "Para.HorzAlign" "1"
    Set-FormulaU $shape "VerticalAlign" "1"
    Set-FormulaU $shape "TxtMarginLeft" "0.08 in"
    Set-FormulaU $shape "TxtMarginRight" "0.08 in"
    Set-FormulaU $shape "TxtMarginTop" "0.05 in"
    Set-FormulaU $shape "TxtMarginBottom" "0.05 in"
    return $shape
}

function Add-Text {
    param(
        $Page,
        [double]$X1,
        [double]$Y1,
        [double]$X2,
        [double]$Y2,
        [string]$Label,
        [double]$FontSize = 10,
        [bool]$Bold = $false,
        [string]$TextColor = "RGB(38,52,61)",
        [int]$Align = 1
    )
    $shape = $Page.DrawRectangle($X1, $Y1, $X2, $Y2)
    $shape.Text = $Label
    Set-FormulaU $shape "FillPattern" "0"
    Set-FormulaU $shape "LinePattern" "0"
    Set-FormulaU $shape "Char.Size" "$FontSize pt"
    Set-FormulaU $shape "Char.Color" $TextColor
    Set-FormulaU $shape "Char.Style" ($(if ($Bold) { "1" } else { "0" }))
    Set-FormulaU $shape "Para.HorzAlign" "$Align"
    Set-FormulaU $shape "VerticalAlign" "1"
    return $shape
}

function Add-Arrow {
    param(
        $Page,
        [double]$X1,
        [double]$Y1,
        [double]$X2,
        [double]$Y2,
        [string]$Color = "RGB(108,122,130)",
        [bool]$Dashed = $false
    )
    $line = $Page.DrawLine($X1, $Y1, $X2, $Y2)
    Set-FormulaU $line "LineColor" $Color
    Set-FormulaU $line "LineWeight" "1.35 pt"
    Set-FormulaU $line "EndArrow" "13"
    if ($Dashed) {
        Set-FormulaU $line "LinePattern" "2"
    }
    return $line
}

function Configure-Page {
    param($Page, [string]$Name)
    $Page.Name = $Name
    $Page.PageSheet.CellsU("PageWidth").ResultIU = 13.33
    $Page.PageSheet.CellsU("PageHeight").ResultIU = 7.50
    $Page.PageSheet.CellsU("DrawingScale").ResultIU = 1.0
    $Page.PageSheet.CellsU("PageScale").ResultIU = 1.0
}

$C = @{
    Ink = "RGB(38,52,61)"
    Muted = "RGB(108,122,130)"
    White = "RGB(255,255,255)"
    Dark = "RGB(41,68,95)"
    Blue = "RGB(49,93,147)"
    BlueFill = "RGB(233,239,248)"
    Teal = "RGB(52,126,134)"
    TealFill = "RGB(231,242,243)"
    Green = "RGB(78,138,90)"
    GreenFill = "RGB(233,244,235)"
    Gold = "RGB(184,135,27)"
    GoldFill = "RGB(255,243,213)"
    Risk = "RGB(184,94,69)"
    RiskFill = "RGB(248,236,232)"
    Grey = "RGB(152,167,174)"
    GreyFill = "RGB(245,247,248)"
}

$visio = $null
$doc = $null
try {
    $visio = New-Object -ComObject Visio.Application
    $visio.Visible = $false
    $visio.AlertResponse = 7
    $doc = $visio.Documents.Add("")

    # ------------------------------------------------------------------
    # Page 1: recommended manuscript objective.
    # ------------------------------------------------------------------
    $p1 = $doc.Pages.Item(1)
    Configure-Page $p1 "推荐论文总损失"

    Add-Text $p1 0.45 6.92 12.88 7.38 "ABCGS 总体训练目标（推荐投稿版本）" 18 $true $C.Dark | Out-Null
    Add-Box $p1 0.60 5.78 12.73 6.65 "L_total = lambda_rec L_rec + lambda_obs L_obs + lambda_low(t) L_low + lambda_ref(t) L_ref + L_FR-GEC" $C.Dark $C.Dark 15 $true $C.White 0.12 | Out-Null

    $moduleY1 = 3.15
    $moduleY2 = 5.08
    $w = 2.40
    $xs = @(0.40, 2.98, 5.56, 8.14, 10.72)

    Add-Box $p1 $xs[0] $moduleY1 ($xs[0] + $w) $moduleY2 ("重建一致性  L_rec`r`n`r`nL_rec = (1-lambda_s)L1(x_hat,x*)`r`n+ lambda_s[1-SSIM(x_hat,x*)]") $C.BlueFill $C.Blue 8.5 $false $C.Ink | Out-Null
    Add-Box $p1 $xs[1] $moduleY1 ($xs[1] + $w) $moduleY2 ("压缩观测一致性  L_obs`r`n`r`nL_obs = d(J_tilde_q(x_hat), y)`r`n`r`n渲染图经压缩模拟后解释输入JPEG") $C.TealFill $C.Teal 8.5 $false $C.Ink | Out-Null
    Add-Box $p1 $xs[2] $moduleY1 ($xs[2] + $w) $moduleY2 ("低频结构锚点  L_low`r`n`r`nL_low = (1/N_low) sum`r`nM_low rho(DeltaC/255)`r`n`r`nM_low = 1[u+v<=3]") $C.GreenFill $C.Green 8.3 $false $C.Ink | Out-Null
    Add-Box $p1 $xs[3] $moduleY1 ($xs[3] + $w) $moduleY2 ("量化可靠参考  L_ref`r`n`r`nL_ref = sum M_ref G_Q rho(DeltaC/255)`r`n/ sum M_ref G_Q`r`n`r`nM_ref = 1[3<u+v<=5]") $C.GoldFill $C.Gold 8.1 $false $C.Ink | Out-Null
    Add-Box $p1 $xs[4] $moduleY1 ($xs[4] + $w) $moduleY2 ("Gaussian容量校准  L_FR-GEC`r`n`r`nL_FR = gamma(t)[lambda_opa L_opa`r`n+ lambda_scl L_scl]`r`n`r`n只约束高风险小尺度高opacity Gaussian") $C.RiskFill $C.Risk 8.0 $false $C.Ink | Out-Null

    foreach ($x in $xs) {
        Add-Arrow $p1 ($x + $w / 2.0) $moduleY2 ($x + $w / 2.0) 5.78 $C.Muted | Out-Null
    }

    Add-Box $p1 0.60 0.82 6.45 2.48 ("DCT监督对定义`r`n`r`nC_sim = DCT(Y(J_tilde_q(x_hat)))`r`nC_obs = DCT(Y(y))`r`nDeltaC = C_sim - C_obs`r`n`r`nrho(z) = sqrt(z^2 + eps^2),  eps = 1e-3") $C.GreyFill $C.Grey 9.0 $false $C.Ink | Out-Null
    Add-Box $p1 6.82 0.82 12.73 2.48 ("FR-GEC表示域约束`r`n`r`nr_j = block-risk at projected center pi(g_j)`r`nL_opa = mean_j[sg(r_j) alpha_j^2 exp(-s_j/sigma)]`r`nL_scl = mean_j[sg(r_j) ReLU(s_floor-s_j)^2 / s_floor^2]`r`n`r`n建议初始量级：lambda_opa=1e-6, lambda_scl=2e-7") $C.RiskFill $C.Risk 8.6 $false $C.Ink | Out-Null
    Add-Text $p1 0.65 0.25 12.68 0.62 "主方法：固定频带 Mask + Q-table可靠性；不使用 Adaptive Gate，不使用 Relaxed-Bin Loss。" 8.5 $true $C.Muted | Out-Null

    # ------------------------------------------------------------------
    # Page 2: exact current-code objective and switches.
    # ------------------------------------------------------------------
    $p2 = $doc.Pages.Add()
    Configure-Page $p2 "当前代码真实状态"

    Add-Text $p2 0.45 6.92 12.88 7.38 "当前代码实际执行的总损失与开关状态" 18 $true $C.Dark | Out-Null

    Add-Box $p2 0.60 5.55 12.73 6.48 ("L_pre = 0.2 L_base + 1.0 L_obs + 1.0 L_enh + 0.05 L_freq + 0.02 L_block + 0.10 L_cycle") $C.BlueFill $C.Blue 14 $true $C.Ink 0.10 | Out-Null
    Add-Arrow $p2 6.665 5.55 6.665 5.15 $C.Blue | Out-Null
    Add-Box $p2 0.60 4.22 12.73 5.15 ("L_view = w_view(q) L_pre + 1e-3 L_opa-reg + 1e-3 L_scale-reg") $C.TealFill $C.Teal 14 $true $C.Ink 0.10 | Out-Null
    Add-Arrow $p2 6.665 4.22 6.665 3.82 $C.Teal | Out-Null
    Add-Box $p2 0.60 2.88 12.73 3.82 ("L_code = L_view + lambda_low(t) L_low + lambda_ref(t) L_ref + 0 x L_FR-GEC") $C.Dark $C.Dark 14 $true $C.White 0.10 | Out-Null

    Add-Box $p2 0.60 0.72 4.45 2.38 ("当前开启（True）`r`n`r`nDiffJPEG / quality interval`r`nL_enh, L_freq, L_block, L_cycle`r`nview weighting + view regularization`r`nL_low + L_ref") $C.GreenFill $C.Green 9.2 $false $C.Ink | Out-Null
    Add-Box $p2 4.72 0.72 8.58 2.38 ("当前关闭（False）`r`n`r`nAdaptive DCT Gate`r`nFR-GEC opacity-size branch`r`nFR-GEC Quality-DCT branch`r`nDual render") $C.GreyFill $C.Grey 9.2 $false $C.Ink | Out-Null
    Add-Box $p2 8.85 0.72 12.73 2.38 ("DCT权重调度`r`n`r`nlambda_low(t): 0 -> 5e-4`r`nstep 7000 -> 9500`r`n`r`nlambda_ref(t): 0 -> 2e-4`r`nstep 7500 -> 9500") $C.GoldFill $C.Gold 9.0 $false $C.Ink | Out-Null

    Add-Text $p2 0.70 0.20 12.63 0.53 "重要：若论文采用第一页公式，需要启用并验证稳定版 FR-GEC，同时通过消融决定 L_freq / L_block / L_cycle 是否保留在主方法。" 8.5 $true $C.Risk | Out-Null

    if (Test-Path $outVsdx) { Remove-Item -Force $outVsdx }
    $doc.SaveAs($outVsdx)

    if (Test-Path $preview1) { Remove-Item -Force $preview1 }
    if (Test-Path $preview2) { Remove-Item -Force $preview2 }
    $p1.Export($preview1)
    $p2.Export($preview2)

    Write-Output "Created: $outVsdx"
    Write-Output "Preview: $preview1"
    Write-Output "Preview: $preview2"
}
finally {
    if ($null -ne $doc) {
        try { $doc.Close() } catch {}
        [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($doc) | Out-Null
    }
    if ($null -ne $visio) {
        try { $visio.Quit() } catch {}
        [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($visio) | Out-Null
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
