"""Launch the queue. Publication is opt-in and runs after the final audit only."""
import sys,subprocess,traceback,os
from queue_h import WORK,ROOT,main
if __name__=='__main__':
    import msvcrt
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'queue.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            main()
            if '--publish' in sys.argv:
                subprocess.run([sys.executable,'-u','scripts/publish.py'],check=True,cwd=ROOT)
        except BaseException:
            (WORK/'last_error.log').write_text(traceback.format_exc(),encoding='utf8')
            raise
