$ErrorActionPreference = 'Stop'

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $projectDir 'build'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$pdflatexCmd = Get-Command 'pdflatex.exe' -ErrorAction SilentlyContinue
$bibtexCmd = Get-Command 'bibtex.exe' -ErrorAction SilentlyContinue
if (-not $pdflatexCmd) {
    $candidate = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64\pdflatex.exe'
    if (Test-Path -LiteralPath $candidate) { $pdflatex = $candidate }
}
else { $pdflatex = $pdflatexCmd.Source }
if (-not $bibtexCmd) {
    $candidate = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64\bibtex.exe'
    if (Test-Path -LiteralPath $candidate) { $bibtex = $candidate }
}
else { $bibtex = $bibtexCmd.Source }
if (-not $pdflatex) { throw 'pdflatex introuvable. Installez MiKTeX ou ajoutez son dossier bin/x64 au PATH.' }
if (-not $bibtex) { throw 'bibtex introuvable. Vérifiez l''installation MiKTeX et les composants installés.' }

Push-Location $projectDir
try {
    & $pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=build' 'main.tex'
    if ($LASTEXITCODE -ne 0) { throw 'Premier passage pdflatex en échec.' }
    & $bibtex 'build/main'
    if ($LASTEXITCODE -ne 0) { throw 'Passage BibTeX en échec.' }
    for ($pass = 1; $pass -le 2; $pass++) {
        & $pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=build' 'main.tex'
        if ($LASTEXITCODE -ne 0) { throw "Passage pdflatex $($pass + 1) en échec." }
    }
}
finally { Pop-Location }

$pdf = Join-Path $buildDir 'main.pdf'
if (-not (Test-Path -LiteralPath $pdf)) { throw 'La compilation n''a pas produit build/main.pdf.' }
$finalPdf = Join-Path $buildDir 'rapport_complet_2d_3d.pdf'
Move-Item -LiteralPath $pdf -Destination $finalPdf -Force
$pdfinfoCmd = Get-Command 'pdfinfo.exe' -ErrorAction SilentlyContinue
$pdfinfo = if ($pdfinfoCmd) { $pdfinfoCmd.Source } else { Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64\pdfinfo.exe' }
if (Test-Path -LiteralPath $pdfinfo) { & $pdfinfo $finalPdf | Select-String '^Pages:' }
Write-Output "PDF créé : $finalPdf"
