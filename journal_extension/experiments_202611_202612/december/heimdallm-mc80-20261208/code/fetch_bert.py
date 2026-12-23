import hashlib, json, subprocess, os
from pathlib import Path
root=Path.cwd()
model=root/'models/bert-base-uncased'
model.mkdir(parents=True,exist_ok=True)
meta=json.loads((root/'bert_hub_manifest.json').read_text())
assert meta['sha']=='86b5e0934494bd15c9632b12f734a8a67f723594'
for name in ('config.json','vocab.txt','tokenizer.json','tokenizer_config.json','pytorch_model.bin'):
 item=next(row for row in meta['siblings'] if row['rfilename']==name)
 target=model/name
 tmp=target.with_suffix('.download')
 url='https://huggingface.co/google-bert/bert-base-uncased/resolve/'+meta['sha']+'/'+name
 subprocess.run(['curl','--retry','3','--connect-timeout','12','--max-time','1200','-fsSL',url,'-o',str(tmp)],check=True)
 assert tmp.stat().st_size==item['size'],(name,tmp.stat().st_size,item['size'])
 h=hashlib.sha256() if 'lfs' in item else hashlib.sha1(('blob %d\0'%item['size']).encode())
 with tmp.open('rb') as inp:
  for b in iter(lambda:inp.read(2**20),b''):h.update(b)
 assert h.hexdigest()==(item['lfs']['sha256'] if 'lfs' in item else item['blobId']),name
 os.replace(tmp,target);print(name,'verified',flush=True)
