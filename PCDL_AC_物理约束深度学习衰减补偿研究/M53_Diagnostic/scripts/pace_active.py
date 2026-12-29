"""Pace only the three already identified workers of this run on Windows."""
import ctypes as c, time,sys
from ctypes import wintypes as w
k=c.WinDLL("kernel32",use_last_error=True)
nt=c.WinDLL("ntdll")
k.OpenProcess.restype=w.HANDLE
for fn in (nt.NtSuspendProcess,nt.NtResumeProcess,k.CloseHandle,k.WaitForSingleObject):
    fn.argtypes=[w.HANDLE] if fn != k.WaitForSingleObject else [w.HANDLE,w.DWORD]
workers=[k.OpenProcess(0x100800,False,int(pid)) for pid in sys.argv[1:]]
assert all(workers)
def alive(h):
    return k.WaitForSingleObject(h,0)==258
# The training worker was paused once before starting this controller.
nt.NtResumeProcess(workers[0])
try:
    while any(alive(h) for h in workers):
        time.sleep(.082)
        paused=[]
        try:
            for h in workers:
                if alive(h) and nt.NtSuspendProcess(h)==0:
                    paused.append(h)
            time.sleep(.115)
        finally:
            for h in paused:
                nt.NtResumeProcess(h)
finally:
    for h in workers:
        k.CloseHandle(h)
