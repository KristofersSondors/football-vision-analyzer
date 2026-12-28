$e="outputs/research/holdout-v37"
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
Invoke-FootballTrial lock scripts/lock_v37.py verify
foreach($n in '600','004'){
 $p="$e/v_G-vNjfx1GGc_c$n"
 Invoke-FootballTrial "$n-setup" "$e/setup_v30.py" $n
 Invoke-FootballTrial "$n-adapt" "$e/adapt_v30.py" $n
 foreach($a in 'small','coco','v19','v21'){Invoke-FootballTrial "$n-det-$a" "$p/infer_v30.py" $a}
 foreach($a in 'small','v19','v19b','v21'){Invoke-FootballTrial "$n-track-$a" "$p/replay.py" $a}
 Invoke-FootballTrial "$n-repair" "$p/repair.py" run
}
Invoke-FootballTrial filter "$e/broadcast_v31.py" refresh
Invoke-FootballTrial verify scripts/lock_v37.py verify
Invoke-FootballTrial predict scripts/test_holdout_v37.py predict
Invoke-FootballTrial results scripts/test_holdout_v37.py score
