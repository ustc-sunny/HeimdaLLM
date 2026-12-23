"""Launch the one authorized immutable queue in its own session."""
import subprocess
from common import *
assert json.loads((ROOT/'REVIEW_GATE.json').read_text())['status']=='pass'
assert not (ROOT/'LAUNCH.json').exists()
assert not (ROOT/'QUEUE_STATUS.json').exists()
guard()
write(ROOT/'EXECUTION_SOURCE_MANIFEST.json',{'time':time.time(),
 'sha256':{str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'code').glob('*.py'))}})
with (ROOT/'launcher.log').open('x') as log:
 p=subprocess.Popen(['/usr/bin/python3',str(ROOT/'code/pipeline.py')],cwd=ROOT,env=env(),
  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
write(ROOT/'LAUNCH.json',{'pid':p.pid,'time':time.time(),'scope':'7 artifacts then14 endpoints; stop on failure, no retry'})
print(json.dumps({'launched_pid':p.pid,'root':str(ROOT)}))
