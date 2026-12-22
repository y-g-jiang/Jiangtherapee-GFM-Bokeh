"""Keep a bounded startup diagnostic next to the private runtime."""
import sys,os,traceback
from .config import HOME
def main():
    HOME.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault("CUDA_CACHE_PATH",str(HOME/"cache"/"cuda"))
    (HOME/"cache"/"cuda").mkdir(exist_ok=True,parents=True)
    sys.stdout=sys.stderr=open(HOME/'last-session.log','w',encoding='utf8',buffering=1)
    try:
        from .app import main as run
        return run()
    except Exception as e:
        traceback.print_exc()
        if os.name=='nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(0,str(e)+'\n'+str(HOME/'last-session.log'),'Bokeh Lab',16)
        return 1
if __name__=='__main__':sys.exit(main())
