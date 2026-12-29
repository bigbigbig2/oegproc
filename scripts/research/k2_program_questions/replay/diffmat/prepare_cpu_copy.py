from pathlib import Path
import shutil,hashlib,json,difflib
ROOT=Path(r'D:\oegproc');W=ROOT/'artifacts/tmp_probes/k2_diffmat_qualification_20261229';O=ROOT/'open_source_refs/diffmat';I=W/'cpu_source';I.mkdir(exist_ok=True)
shutil.copytree(O/'diffmat',I/'diffmat',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(O/'LICENSE',I/'LICENSE')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={}
for x in ('diffmat/core/fxmap/engine_v2.py','diffmat/translator/graph_trans.py'):
 p=I/x;raw=p.read_text('utf8');text=raw
 if 'engine_v2' in x:
  assert text.count('ti.init(arch=ti.gpu)')==1
  text=text.replace('ti.init(arch=ti.gpu)','ti.init(arch=ti.cpu, cpu_max_num_threads=2)')
 else:
  old='''        self.input_generator = ExtInputGenerator(
            self.root, res, toolkit_path=toolkit_path,
            source_path=source_path or (root if not isinstance(root, ET.Element) else None))'''
  new='''        # CPU-only qualification: external data must never be silently substituted.
        # Skip toolkit initialization only for a wholly internal graph.
        self.input_generator = None
        if external_noise or any(isinstance(t, ExternalInputNT) for t in self.node_translators):
            self.input_generator = ExtInputGenerator(
                self.root, res, toolkit_path=toolkit_path,
                source_path=source_path or (root if not isinstance(root, ET.Element) else None))'''
  assert text.count(old)==1;text=text.replace(old,new)
  old='''        # Generate external input images
        if gen_external_input:'''
  new='''        # Generate external input images
        if self.input_generator is None and gen_external_input:
            raise RuntimeError('CPU-only qualification requires gen_external_input=False')
        if not gen_external_input and any(isinstance(t, ExternalInputNT) for t in self.node_translators):
            raise RuntimeError('External nodes require unchanged actual SAT execution; no proxy')
        if gen_external_input:'''
  assert text.count(old)==1;text=text.replace(old,new)
 p.write_text(text,'utf8')
 files[x]={'upstream_sha':sha(O/x),'adapted_sha':sha(p),'diff':list(difflib.unified_diff(raw.splitlines(),text.splitlines(),fromfile='upstream/'+x,tofile='adapted/'+x,lineterm=''))}
(W/'environment_adapter.json').write_text(json.dumps(dict(upstream='https://github.com/mit-gfx/diffmat',revision='22f7976ce698cb3db2337f84fad7a37bdb9f1ef3',license='Adobe MIT noncommercial research license',license_sha=sha(O/'LICENSE'),files=files),indent=2),'utf8')
print('CPU ADAPTER READY',flush=True)
