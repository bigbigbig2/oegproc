"""Reproduce the isolated original Ebsynth 7x7 dispatch port; the actual core body stays unchanged."""
from pathlib import Path
import subprocess,hashlib
ROOT=Path(__file__).resolve().parents[3];a=ROOT/'artifacts/tmp_probes/k2_chart_coverage_20261228/ebsynth_author';w=ROOT/'artifacts/tmp_probes/k2_correspondence_20261228/asan_diag'
def main():
    assert subprocess.check_output(['git','-c',f'safe.directory={a.as_posix()}','-C',str(a),'rev-parse','HEAD'],text=True).strip()=='2f5c97c0c21a86bb7334dee61453623e6a3d41c3'
    p=(a/'src/ebsynth_cpu.cpp').read_text('utf8');start=p.index('  void (*const dispatchEbsynth');end=p.index('    dispatchEbsynth[numGuideChannels-1][numStyleChannels-1]',start)
    p=p[:start]+'  if(numGuideChannels==7 && numStyleChannels==7)\n  {\n'+p[end:].replace('dispatchEbsynth[numGuideChannels-1][numStyleChannels-1]','ebsynthCpu<7,7>',1)
    q=Path(__file__).with_name('ebsynth_cli_adapter.cpp').read_text('utf8').replace('#include "ebsynth.h"','#include "ebsynth.h"\n#include "ebsynth_cpu.h"').replace('||!ebsynthBackendAvailable(EBSYNTH_BACKEND_CPU)','').replace('ebsynthRun(EBSYNTH_BACKEND_CPU,','ebsynthRunCpu(')
    for f,s in [(w/'cpu_diagnostic.cpp',p),(w/'diag_main.cpp',q)]:
        if f.is_file():assert f.read_text('utf8')==s
        else:f.write_text(s,'utf8',newline='\n')
        print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    print('Original actual O2 build command in',w/'build_direct.cmd')
if __name__=='__main__':main()
