$d="outputs/research/holdout-v30"
$env:PYTHONPATH="$PWD/scripts;$PWD/src"
$env:OMP_NUM_THREADS="1"
function Invoke-HoldoutStep($p,$s,$a) {
 $log="$p/$s-$a.log"
 Write-Output "$(Get-Date -Format o) $p $s $a"
 .venv/Scripts/python -u "$p/$s.py" $a *> $log
 if($LASTEXITCODE){Get-Content $log -Tail 10;throw "failed $s $a"}
}
foreach($n in 10,11){
 $p="$d/v_ITo3sCnpw_k_c0$n"
 $last=if($n -eq 10){500}else{700}
 while(!(Test-Path "$p/v21/*-$last.npz")){Start-Sleep -Seconds 10}
 foreach($a in 'small','v19','v19b','v21'){Invoke-HoldoutStep $p replay $a}
 Invoke-HoldoutStep $p repair run
}
foreach($n in 10,11){Invoke-HoldoutStep "$d/v_ITo3sCnpw_k_c0$n" score run}
