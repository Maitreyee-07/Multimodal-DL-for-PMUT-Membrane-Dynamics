param(
    [Parameter(Mandatory = $true)][string]$BasePath,
    [Parameter(Mandatory = $true)][string]$SectionPath,
    [Parameter(Mandatory = $true)][string]$BackupPath
)

$ErrorActionPreference = 'Stop'
$baseResolved = (Resolve-Path -LiteralPath $BasePath).Path
$sectionResolved = (Resolve-Path -LiteralPath $SectionPath).Path
$backupParent = Split-Path -Parent $BackupPath
if (-not (Test-Path -LiteralPath $backupParent)) {
    New-Item -ItemType Directory -Path $backupParent -Force | Out-Null
}
Copy-Item -LiteralPath $baseResolved -Destination $BackupPath -Force

$word = $null
$baseDocument = $null
$sectionDocument = $null

function Set-ParagraphTextByPrefix {
    param(
        [Parameter(Mandatory = $true)]$Document,
        [Parameter(Mandatory = $true)][string]$Prefix,
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Replacement,
        [int]$BoldPrefixLength = 0
    )

    foreach ($paragraph in $Document.Paragraphs) {
        $text = $paragraph.Range.Text.TrimEnd([char]13, [char]7)
        if ($text.StartsWith($Prefix, [System.StringComparison]::Ordinal)) {
            $range = $paragraph.Range.Duplicate
            if ($range.End -gt $range.Start) { $range.End = $range.End - 1 }
            $range.Text = $Replacement
            if ($BoldPrefixLength -gt 0 -and $Replacement.Length -ge $BoldPrefixLength) {
                $boldRange = $Document.Range($range.Start, $range.Start + $BoldPrefixLength)
                $boldRange.Bold = 1
                [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($boldRange)
            }
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($range)
            return $true
        }
    }
    throw "Paragraph prefix not found: $Prefix"
}

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0

    $baseDocument = $word.Documents.Open($baseResolved, $false, $false)
    $sectionDocument = $word.Documents.Open($sectionResolved, $false, $true)

    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '8 August 2026' -Replacement '1 September 2026')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'Overall outcome' -BoldPrefixLength 15 -Replacement 'Overall outcome The project established a clean electrical characterization workflow, completed DHM preprocessing and baseline reconstruction in Experiment 5, and then trained a two-stage electrical-to-DHM virtual microscope in Experiment 6. Across held-out M1_4V and M1_10V conditions, the virtual microscope achieved 0.7243 rad circular RMSE and circular R2 = 0.7242 for dynamic phase. This is a phase-only M1 feasibility result and does not yet establish generalization across devices, modes, or acquisition sessions.')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'Four completed experiment pipelines' -Replacement 'The complete workflow now spans six experiment stages. Experiments 1-4 established electrical loading, characterization, extrapolation, classification, spectral analysis, inverse voltage estimation, and statistic forecasting. Experiment 5 added DHM cycle preprocessing, an H=3 harmonic target, acquisition-level splitting, and ridge/latent-diffusion baselines. Experiment 6 added explicit cross-modal alignment and a deterministic spatial decoder that produces held-out M1 dynamic phase maps from processed electrical data.')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'DHM phase frames are readable' -Replacement 'DHM phase frames are readable as 800 x 800 float32 arrays after a 23-byte header; the workspace contains 1,930 frames for M1 across 1-10 V. The Experiment 6 two-stage model achieved a held-out dynamic-phase circular RMSE of 0.7243 rad and circular R2 of 0.7242.')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'The project goal is to infer PMUT operating state' -Replacement 'The project goal is to infer PMUT operating state and mechanical behavior from easily measured electrical signals, then progress toward displacement-map and stress-map reconstruction. Experiments 1-4 establish the electrical evidence base; Experiment 5 prepares and compresses the DHM cycles; Experiment 6 demonstrates a first acquisition-level electrical-to-dynamic-phase reconstruction model for M1.')

    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '6. DHM binary-loading and phase-map validation' -Replacement '6. Experiment 5 - DHM preprocessing, baseline reconstruction, and original physics foundation')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '7. Experiment 5 - proposed physics foundation' -Replacement '7. Experiment 6 - two-stage virtual microscope and M1 feasibility experiment')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '8. Cross-experiment conclusions' -Replacement 'Sources and reproducibility - implementation artifacts, metrics, and saved predictions')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'Appendices - figure register' -Replacement '')

    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '6. Experiment 5 - proposed physics foundation' -Replacement '6. Experiment 5 - original physics foundation and preprocessing context')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix 'Status' -BoldPrefixLength 7 -Replacement 'Status This section preserves the original physics-reconstruction proposal. The completed Experiment 5 work subsequently implemented DHM cycle preprocessing, H=3 harmonic targets, acquisition-level splitting, and ridge/latent-diffusion baselines; Experiment 6 then implemented the trainable two-stage virtual microscope.')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '7.1 Proposed chain' -Replacement '6.1 Proposed chain')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '7.2 What the completed experiments contribute' -Replacement '6.2 What the completed experiments contribute')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '7.3 Assumptions that must be tested' -Replacement '6.3 Assumptions that must be tested')
    [void](Set-ParagraphTextByPrefix -Document $baseDocument -Prefix '7.4 Recommended first validation' -Replacement '6.4 Recommended first validation')

    $destination = $baseDocument.Range($baseDocument.Content.End - 1, $baseDocument.Content.End - 1)
    $destination.InsertBreak(7)
    $destination.Collapse(0)

    $sourceRange = $sectionDocument.Content.Duplicate
    if ($sourceRange.End -gt $sourceRange.Start) { $sourceRange.End = $sourceRange.End - 1 }
    $sourceRange.Copy()
    $destination.PasteAndFormat(19)

    $baseDocument.Fields.Update() | Out-Null
    $baseDocument.Save()
    Write-Output $baseResolved
}
finally {
    if ($sectionDocument) { $sectionDocument.Close($false) }
    if ($baseDocument) { $baseDocument.Close($false) }
    if ($word) { $word.Quit() }
    if ($sectionDocument) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($sectionDocument) }
    if ($baseDocument) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($baseDocument) }
    if ($word) { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
