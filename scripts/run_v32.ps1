$e="outputs/research/holdout-v32"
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
Invoke-FootballTrial lock scripts/holdout_v32.py verify
foreach($n in '09','07'){
 $p="$e/v_i2_L4qquVg0_c0$n"
 Invoke-FootballTrial "$n-setup" "$e/setup_v30.py" $n
 Invoke-FootballTrial "$n-adapt" "$e/adapt_v30.py" $n
 foreach($a in 'small','coco','v19','v21'){Invoke-FootballTrial "$n-det-$a" "$p/infer_v30.py" $a}
 foreach($a in 'small','v19','v19b','v21'){Invoke-FootballTrial "$n-track-$a" "$p/replay.py" $a}
 Invoke-FootballTrial "$n-repair" "$p/repair.py" run
}
Invoke-FootballTrial filter "$e/broadcast_v31.py" refresh
Invoke-FootballTrial verify scripts/holdout_v32.py verify
foreach($n in '09','07'){Invoke-FootballTrial "$n-score" "$e/v_i2_L4qquVg0_c0$n/score.py" run}
Invoke-FootballTrial results "$e/score_broadcast_v31.py" run
