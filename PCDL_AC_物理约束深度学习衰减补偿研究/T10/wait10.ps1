$ErrorActionPreference='Stop'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($i in 1..360) {
  if (@(Get-ChildItem mixed*.log | Where-Object { (Get-Content $_.FullName -Tail 1) -match '^\[750,' }).Count -eq 3) {
    foreach ($name in 'paired','weak') {Start-Process -FilePath D:\pcdl6\env\Scripts\python.exe -ArgumentList @('stress10.py',$name) -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -RedirectStandardOutput "final_$name.log" -RedirectStandardError "final_$name.err"}
    D:\pcdl6\env\Scripts\python.exe benchmark10.py
    if ($LASTEXITCODE -eq 0) {D:\pcdl6\env\Scripts\python.exe figures10.py}
    exit $LASTEXITCODE
  }
  Start-Sleep -Seconds 1
}
exit 1
