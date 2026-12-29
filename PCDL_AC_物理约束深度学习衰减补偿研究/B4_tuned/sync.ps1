$old='C:\Users\DELL\Documents\ChatGPT\组会报告\B4_tuned'
for($i=0;$i -lt 100;$i++){
 foreach($f in Get-ChildItem "$old/out/6101*_30_*_30_48.json"){
    if(!(Test-Path "out/$($f.Name)")){Copy-Item "$old/out/$($f.BaseName).*" out}
 }
 if((Get-ChildItem out/*.json).Count -eq 36){break}
 Start-Sleep 2
}
if((Get-ChildItem out/*.json).Count -ne 36){throw 'incomplete'}
$py='D:\pcdl6\env\Scripts\python.exe'
& $py scripts/eval.py --verify
if($LASTEXITCODE -eq 0){& $py scripts/table.py | Tee-Object results.txt}
