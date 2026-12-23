param([switch]$CPU,[switch]$DownloadResearchModel,[string]$JtlArchive,[string]$JtlSource=$env:BOKEH_JTL)
$ErrorActionPreference="Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$root=(Get-Location).Path
$homePath=Join-Path $root ".runtime"
$localConfig=Join-Path $homePath 'local.env'
$previous=@()
if (Test-Path -LiteralPath $localConfig) {
    $previous=@([IO.File]::ReadAllLines($localConfig))
    if (!$JtlSource) {
        $saved=$previous | Where-Object { $_ -match '^BOKEH_JTL=' } | Select-Object -Last 1
        if ($saved) { $JtlSource=$saved.Substring(10) }
    }
}
New-Item -ItemType Directory -Force -Path $homePath,"$homePath\tmp","$homePath\pip" | Out-Null
$env:TMP="$homePath\tmp"
$env:TEMP=$env:TMP
$env:PIP_CACHE_DIR="$homePath\pip"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:GIT_TERMINAL_PROMPT="0"
function Invoke-Checked {
    param([string]$Bin,[string[]]$ArgumentList)
    & $Bin @ArgumentList
    if($LASTEXITCODE -ne 0){throw "Failed running $Bin"}
}
function Install-Repository {
    param([string]$Project,[string]$Folder,[string]$Sha)
    $p=Join-Path $homePath $Folder
    if (-not (Test-Path "$p\.git")) {
        Invoke-Checked git @('init',$p)
        Invoke-Checked git @('-C',$p,'remote','add','origin',"https://github.com/$Project.git")
    }
    $installed=git -C $p rev-parse --verify -q HEAD
    if($installed -ne $Sha) {
        Invoke-Checked git @('-C',$p,'fetch','--depth=1','origin',$Sha)
        Invoke-Checked git @('-C',$p,'checkout','--detach',$Sha)
    }
    if((git -C $p rev-parse HEAD) -ne $Sha){throw "Unexpected version of $Project"}
}
Get-Command git,node | Out-Null
$jtlPin='e0aaffcd57c8f0c6c79bce2bf37825531e4b49cb'
$managed=Join-Path $homePath 'jtl'
if (!$JtlSource) { $JtlSource=$managed }
# local.env also records the managed checkout on subsequent runs. Upgrade
# only a clean, detached previous pin. Never check out over a user's branch.
if ([IO.Path]::GetFullPath($JtlSource).TrimEnd([char[]]'\/') -eq $managed) {
    $install=!(Test-Path -LiteralPath (Join-Path $managed 'engine.py'))
    if (Test-Path -LiteralPath (Join-Path $managed '.git')) {
        $current=git -C $managed rev-parse --verify -q HEAD
        if ($current) {
            $install=$false
            if ($current -in @('f9db5d066d2b7682747abec02a80e1a6479c7d33','f7f11d7bdbb0d2caa16f7019a3fbbf309360bf89')) {
                $branch=git -C $managed branch --show-current
                if ($LASTEXITCODE -ne 0 -or $branch) { throw 'Update your local JTL branch to include M9 and M10-R calibration.' }
                $dirty=git -C $managed status --porcelain --untracked-files=no
                if ($LASTEXITCODE -ne 0 -or $dirty) { throw 'Local JTL edits found. Preserve your changes before updating JTL.' }
                $install=$true
            }
        }
    }
    if ($install) { Install-Repository "y-g-jiang/Jiangtherapee-To-Leica" "jtl" $jtlPin }
}
if (!(Test-Path -LiteralPath (Join-Path $JtlSource 'adobe_input.py')) -or
    !(Test-Path -LiteralPath (Join-Path $JtlSource 'engine.py')) -or
    !(Test-Path -LiteralPath (Join-Path $JtlSource 'm9_spectral.py')) -or
    !(Select-String -LiteralPath (Join-Path $JtlSource 'm9_spectral.py') -Quiet -SimpleMatch 'def m9_response(') -or
    !(Test-Path -LiteralPath (Join-Path $JtlSource 'm10r.py')) -or
    !(Select-String -LiteralPath (Join-Path $JtlSource 'm10r.py') -Quiet -SimpleMatch 'def firmware_response(') -or
    !(Select-String -LiteralPath (Join-Path $JtlSource 'm10r.py') -Quiet -SimpleMatch 'CALIBRATION=') -or
    !(Test-Path -LiteralPath (Join-Path $JtlSource 'assets/m10r/M10R-meter.exe')) -or
    !(Test-Path -LiteralPath (Join-Path $JtlSource 'release_info.py')) -or
    !(Select-String -LiteralPath (Join-Path $JtlSource 'release_info.py') -Quiet -SimpleMatch "VERSION='1.3.5'")) {
    throw "Set -JtlSource to JTL 1.3.5 with M9 and M10-R calibration and the matching meter (revision $jtlPin)."
}
$env:BOKEH_JTL=(Resolve-Path -LiteralPath $JtlSource).Path
if (-not (Test-Path ".venv\Scripts\python.exe")){
    $runtime=$null
    $installedVersions=(@(& py --list) -join ' ')
    foreach ($version in '-3.11','-3.10'){
        if ($installedVersions -notmatch ('-(?:V:)?' + [regex]::Escape($version.Substring(1)) + '\b')) {continue}
        & py $version -B -c 'import sys'
        if ($LASTEXITCODE -eq 0) { $runtime=$version; break }
    }
    if (-not $runtime){throw "Install 64-bit CPython 3.11 or 3.10 and the Python launcher"}
    Invoke-Checked py @($runtime,'-m','venv','.venv')
}
$python="$root\.venv\Scripts\python.exe"
$torch=if ($CPU){"cpu"}else{"cu124"}
Invoke-Checked $python @('-m','pip','install','--index-url',"https://download.pytorch.org/whl/$torch",'torch==2.6.0','torchvision==0.21.0')
Invoke-Checked $python @('-m','pip','install','-r','requirements.txt')
Install-Repository "anvcor/lens-bench" "lens-bench" "e680eb120bc1a343a45c5dd838adaca3091b756b"
Install-Repository "apple/ml-sharp" "ml-sharp" "aed6527499ef91cba3b54c18d49a870f25947190"
$jtlArgs=@('tools\jtl_models.py','--folder',"$env:BOKEH_JTL\assets\vivid")
if ($JtlArchive) { $jtlArgs+=@('--archive',$JtlArchive) }
Invoke-Checked $python $jtlArgs
$weights="$homePath\sharp.pt"
if (-not (Test-Path $weights)){
    if(-not $DownloadResearchModel){
        Write-Host "Read the Apple research model terms at https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL"
        if((Read-Host "Download the research model for local use? [y/N]") -ne "y"){throw "Model download skipped"}
    }
    Invoke-Checked curl.exe @('-fL','--retry','3','-o',"$weights.part",'https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt')
    Move-Item -LiteralPath "$weights.part" -Destination $weights
}
if ((Get-FileHash $weights -Algorithm SHA256).Hash -ne '94211A75198C47F61FCA7D739BA08A215418D8D398D48FDDF023BACCC24F073D'){throw "Model digest mismatch"}
$env:NUMBA_CACHE_DIR="$homePath\cache\numba"
$env:HF_HOME="$homePath\cache\hf"
$env:TORCH_HOME="$homePath\cache\torch"
Invoke-Checked $python @('-m','unittest','discover','-s','tests')
Invoke-Checked $python @('tools\smoke.py')
Invoke-Checked "$env:SystemRoot\Microsoft.NET\Framework64\v4.0.30319\csc.exe" @('/nologo','/target:winexe','/r:System.Windows.Forms.dll','/out:Jiangtherapee-Bokeh-Lab.exe','tools\Launcher.cs')
$config=@($previous | Where-Object { $_ -notmatch '^BOKEH_JTL=' }) + "BOKEH_JTL=$env:BOKEH_JTL"
[IO.File]::WriteAllLines($localConfig, [string[]]$config, [Text.UTF8Encoding]::new($false))
Write-Host 'Ready. Open Jiangtherapee-Bokeh-Lab.exe.'
