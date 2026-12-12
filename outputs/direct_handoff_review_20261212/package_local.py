from pathlib import Path
import tarfile,time,json,hashlib,subprocess
root=Path('/home/CNS2025331827/docs/play2perfect_agent');out=root/'outputs/direct_handoff_review_20261212';archive=out/'private_evidence_20261212.tar.gz';assert not archive.exists();start=time.monotonic()
selected=[root/p for p in ['AGENTS.md','.gitignore','src','scripts','train','eval','tests','docs','vendor']]
selected += [p for p in (root/'runs').iterdir() if p.is_dir() and p.name[:3].isdigit() and 39<=int(p.name[:3])<=72]
selected.append(root/'runs/000_setup');selected.append(root/'runs/034_final_freeze')
old=json.loads((root/'runs/034_final_freeze/protocol.json').read_text());selected.append(root/old['source'])
selected +=[root/v['path'] for v in old['checkpoints'].values()]
selected +=[p for p in out.iterdir() if p.is_file() and p.suffix in ['.txt','.json','.py','.csv'] and p.name!='package_local.py']
selected.append(out/'isolated_audit_frames')
unique=[]
for p in sorted(set(selected),key=lambda p:len(p.parts)):
 if p.exists() and not any(parent==p or parent in p.parents for parent in unique):unique.append(p)
def keep(info):
 if '__pycache__' in Path(info.name).parts or info.name.endswith('.pyc'):return None
 return info
with tarfile.open(archive,'w:gz',compresslevel=1,dereference=False) as t:
 for p in unique:t.add(p,arcname=str(p.relative_to(root)),recursive=True,filter=keep)
sha=hashlib.sha256(archive.read_bytes()).hexdigest();result={'archive':str(archive),'sha256':sha,'bytes':archive.stat().st_size,'wall_s':time.monotonic()-start,'scope':'Private local evidence, not uploaded; frozen sources/checkpoints/trajectories/videos and current guidance included. Installed IsaacSim/Python environment is not bundled. Symlinks preserve research-machine layout; not advertised as a self-contained cross-machine environment.'}
(out/'archive_manifest.json').write_text(json.dumps(result,indent=2));(out/'archive.sha256').write_text(sha+'  '+archive.name+'\n');print(json.dumps(result,indent=2))
