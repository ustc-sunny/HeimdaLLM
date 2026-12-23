"""Pack a generated JSONL artifact into the frozen cloud HDF5 format."""
import json, subprocess, sys
from common import *

def main():
    arm=sys.argv[1]; assert arm in GENERATED_ARMS
    source=ROOT/'generation'/arm/'synthetic.jsonl'; meta=json.loads((source.parent/'manifest.json').read_text())
    assert meta['status']=='complete' and meta['records']==64 and digest(source)==meta['sha256']
    dest=ROOT/'guidance'/arm
    if dest.exists(): raise FileExistsError(str(dest))
    dest.mkdir(parents=True)
    cmd=[str(FLPY),str(REPO/'journal_extension/pack_synthetic_h5.py'),'--jsonl',str(source),
         '--source-data-file',str(DATA),'--data-out',str(dest/'cloud_data.h5'),
         '--partition-out',str(dest/'cloud_partition.h5'),'--partition-method','synthetic_cloud',
         '--cloud-clients','1','--manifest-out',str(dest/'pack_manifest.json'),'--require-equal-label-counts']
    e=env();e['CUDA_VISIBLE_DEVICES']='';subprocess.run(cmd,cwd=REPO,env=e,check=True)
    write(dest/'manifest.json',{'arm':arm,'records':64,'cloud_data_sha256':digest(dest/'cloud_data.h5'),
          'cloud_partition_sha256':digest(dest/'cloud_partition.h5')})

if __name__=='__main__':main()
