$e="outputs/research/holdout-v47"
$env:PYTHONPATH="$PWD/scripts;$PWD/src"
$env:OMP_NUM_THREADS="1"
$env:TMP=$e
$env:TEMP=$e
function Invoke-FootballTrial($label,$scriptPath,$arm) {
 $log="$e/$label.log"
 Write-Output "$(Get-Date -Format o) $label"
 .venv/Scripts/python -u $scriptPath $arm *> $log
 if($LASTEXITCODE){Get-Content $log -Tail 14;throw "failed $label"}
}
Invoke-FootballTrial lock experiments/v47/setup47.py verify
foreach($n in '033'){
 $p="$e/v_SNGS033_c$n"
 Invoke-FootballTrial "$n-setup" "$e/setup_v30.py" $n
 Invoke-FootballTrial "$n-adapt" "$e/adapt_v30.py" $n
 foreach($a in 'small','coco','v19','v21'){Invoke-FootballTrial "$n-det-$a" "$p/infer_v30.py" $a}
 foreach($a in 'small','v19','v19b','v21'){Invoke-FootballTrial "$n-track-$a" "$p/replay.py" $a}
 Invoke-FootballTrial "$n-repair" "$p/repair.py" run
}
Invoke-FootballTrial filter "$e/broadcast_v31.py" refresh
Invoke-FootballTrial verify experiments/v47/setup47.py verify
Invoke-FootballTrial predict "$e/test_holdout_v37.py" predict



Invoke-FootballTrial visual "outputs/research/validation-v47/predict_v47.py" predict
