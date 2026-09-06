#!/usr/bin/env python3
from pathlib import Path
import os,subprocess,json,xml.etree.ElementTree as ET,shutil,sys
import argparse, hashlib
parser=argparse.ArgumentParser(description="Run each PCFF GPU test in a fresh process and retain XML, raw outputs and optional CUDA profiles.")
parser.add_argument('--build',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--nsys',default='/usr/local/cuda-12.8/bin/nsys')
parser.add_argument('--no-profile',action='store_true')
args=parser.parse_args()
P=args.output.resolve();B=args.build.resolve();P.mkdir(parents=True,exist_ok=True)
binary=B/'bin/mdrun-non-integrator-test';tmp=B/'src/programs/mdrun/tests/Testing/Temporary'
if (P/'gtest_status.json').exists(): raise SystemExit('Use a new output directory to preserve previous evidence')
source=Path(__file__).resolve().parents[2]
manifest={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip(),
          'source_status':subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True),
          'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
for f in sorted((B/'lib').glob('*.so*')):
 if f.is_file(): manifest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(P/'binary_manifest.json').write_text(json.dumps(manifest,indent=2))
env={k:v for k,v in os.environ.items() if not k.startswith(('GMX_','OMP_','GROMACS_BATCH_'))};env.update(OPENBLAS_NUM_THREADS='1',GMX_TEST_EXACT_RESPA_NTOMP_CEILING_OVERRIDE='12')
listing=subprocess.check_output([str(binary),'--gtest_list_tests'],env=env,text=True,stderr=subprocess.DEVNULL);(P/'gtest_inventory.txt').write_text(listing)
name='';tests=[]
for l in listing.splitlines():
 if l and not l.startswith(' '):name=l.split('#')[0].strip()
 elif l.startswith('  '):
  case=name+l.strip().split('#')[0].strip()
  if 'OnGpu/' in case or case.startswith(('PcffGpuSinglePointParity/','PcffGpuResidentParity/','PcffRespaHybridUpdateGpuRestartParity/','PcffRespaHybridNbGpuParity/','PcffRespaHybridBondedGpuParity/','PcffRespaHybridPmeGpuParity/','PcffRespaHybridUpdateGpuParity/')):tests.append(case)
rows=[]
for i,test in enumerate(tests):
 d=P/'cases'/f'{i:02d}';d.mkdir(parents=True,exist_ok=True)
 if (d/'status.json').exists():rows.append(json.loads((d/'status.json').read_text()));continue
 before=set(tmp.glob('*'));envcase=dict(env,GMX_PCFF_RESPA_EVENT_TRACE_DIR=str(d/'events'),GMX_PCFF_M5_SUMMARY_DIR=str(d/'m5'),GMX_PCFF_RESPA_ACTUAL_DIR=str(d/'observables'))
 for n in ['events','m5','observables']:(d/n).mkdir(exist_ok=True)
 cmd=[str(binary),'--gtest_filter='+test,'--gtest_output=xml:'+str(d/'result.xml'),'-ntomp','2','-nodelete-temporary-files']
 profile=[args.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--force-overwrite=true','-o',str(d/'cuda'),*cmd]
 if args.no_profile: profile=cmd
 (d/'command.json').write_text(json.dumps(dict(test=test,command=profile,environment={k:v for k,v in envcase.items() if k.startswith(('GMX_','OMP_','OPENBLAS'))}),indent=2))
 with (d/'stdout.log').open('w') as f:r=subprocess.run(profile,cwd=d,env=envcase,stdout=f,stderr=subprocess.STDOUT)
 dest=d/'raw';dest.mkdir(exist_ok=True)
 for f in list(tmp.iterdir()):
  if f.name.startswith(test.replace('/', '_').replace('.', '_')):
   if (dest/f.name).exists():
    if f.is_dir(): shutil.rmtree(dest/f.name)
    else: (dest/f.name).unlink()
   shutil.move(str(f),str(dest/f.name))
 row=dict(index=i,test=test,returncode=r.returncode,xml=(d/'result.xml').exists())
 if row['xml']:
  t=ET.parse(d/'result.xml').getroot();row.update(tests=int(t.get('tests')),failures=int(t.get('failures')),skipped=sum(int(v.get('skipped','0')) for v in t.findall('testsuite')))
 if row.get('tests') != 1: row['outcome']='ERROR_no_single_test_xml'
 (d/'status.json').write_text(json.dumps(row,indent=2));rows.append(row);(P/'gtest_status.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)

raise SystemExit(0 if all(r.get("tests")==1 and r.get("failures")==0 and r.get("skipped")==0 and r["returncode"]==0 for r in rows) else 1)
