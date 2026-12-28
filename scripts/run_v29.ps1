$ErrorActionPreference='Continue'
$d='outputs/research/holdout-v29'
$env:TEMP=$d
$env:TMP=$d
$env:OMP_NUM_THREADS="1"
$env:PYTHONPATH="$PWD/scripts;$PWD/src"
$env:PYTHONIOENCODING="utf-8"
function Wait-DetectorBlocks($name){
    while (!(Test-Path "$d/$name/132877-5900.npz")){
        if((Test-Path "$d/$name.log") -and (Get-Content "$d/$name.log" -Tail 4 | Select-String 'Error:')){throw "Failed $name"}
        Start-Sleep -Seconds 30
    }
}
function Invoke-ExperimentStep($label,$scriptArgs) {
    Write-Output "$(Get-Date -Format o) $label"
    & .venv/Scripts/python -u @scriptArgs *> "$d/$label.log"
    if ($LASTEXITCODE -ne 0){ Get-Content "$d/$label.log" -Tail 12; throw "Failed $label" }
}
foreach($a in 'small','v19','v19b','v21'){
    if($a -eq 'small'){Wait-DetectorBlocks 'coco'}
    elseif($a -ne 'v19b'){Wait-DetectorBlocks $a}
    if(!(Test-Path "$d/$a.done")){
        Invoke-ExperimentStep "prepare-$a" @('-c',"import sys;sys.path.insert(0,'$d/code');import replay as p;p.run(p.M,prepare_only=True,threshold=.40 if p.arm=='v19b' else .35)",$a)
        Set-Content "$d/$a.done" 'prepared'
    }
}
foreach($a in 'small','v19','v19b','v21'){
    Invoke-ExperimentStep "track-$a" @("$d/code/replay.py",$a)
}
Invoke-ExperimentStep 'repairs' @('scripts/repair_v29.py')
Invoke-ExperimentStep 'score' @('scripts/score_v29.py')
Get-Content "$d/score.log" -Tail 9
