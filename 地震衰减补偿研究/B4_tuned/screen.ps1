while ((Get-ChildItem out/6100*.json).Count -lt 18){Start-Sleep 2}
& 'D:\pcdl6\env\Scripts\python.exe' scripts/eval.py --screen
& 'D:\pcdl6\env\Scripts\python.exe' scripts/table.py
