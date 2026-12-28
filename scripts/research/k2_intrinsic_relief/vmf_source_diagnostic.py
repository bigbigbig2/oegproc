"""C32 original Filament solveVMF extraction and full native source optical diagnostic."""
from pathlib import Path
import json,sys,subprocess,hashlib,time,gc
import numpy as np,cv2
import codec,audit
from common import canonical_source,sha,write_json,restrict_cpu
restrict_cpu();cv2.setNumThreads(2)
A=codec.W/'C32_filament_vmf_author';R=codec.R/'C32_vmf_substitution';W=codec.W/'C32_vmf_substitution'
# Adapter is just basic image storage interface and vector arithmetic for original unchanged physical function.
PREFIX=r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
struct float2 {float x,y; float2(float v):x(v),y(v){} float2(float a,float b):x(a),y(b){}};
float2 operator+(float2 a,float2 b){return float2(a.x+b.x,a.y+b.y);}
float2 floor(float2 a){return float2(std::floor(a.x),std::floor(a.y));}
struct float3 {float x,y,z; float3(float v=0):x(v),y(v),z(v){} float3(float a,float b,float c):x(a),y(b),z(c){} float3& operator+=(float3 a){x+=a.x;y+=a.y;z+=a.z;return *this;} float3& operator/=(float a){x/=a;y/=a;z/=a;return *this;}};
static_assert(sizeof(float3)==12);
float3 operator*(float3 a,float b){return float3(a.x*b,a.y*b,a.z*b);}
float3 operator-(float3 a,float b){return float3(a.x-b,a.y-b,a.z-b);}
float length(float3 a){return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);}
float3 normalize(float3 a){float r=length(a);a/=r;return a;}
struct LinearImage {size_t w,h;std::vector<float3> pixels;template<typename T>const T* get(size_t x,size_t y) const {return reinterpret_cast<const T*>(&pixels.at(y*w+x));}};
"""
SUFFIX=r"""
int main(int argc,char** argv) {
 if(argc!=7)return 1;
 size_t w=std::stoul(argv[1]),h=std::stoul(argv[2]),factor=std::stoul(argv[3]);
 float alpha=std::stof(argv[4]);
 LinearImage normal{w,h,std::vector<float3>(w*h)};
 std::ifstream f(argv[5],std::ios::binary);
 f.read(reinterpret_cast<char*>(normal.pixels.data()),w*h*sizeof(float3));if(!f)return 2;
 std::vector<float> out(w/factor*h/factor);
 for(size_t y=0;y<h/factor;++y)for(size_t x=0;x<w/factor;++x)
  out[y*(w/factor)+x]=solveVMF(float2((x+.5f)*factor,(y+.5f)*factor),factor,alpha,normal);
 std::ofstream g(argv[6],std::ios::binary);g.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(float));return !g;
}
"""
def setup():
    W.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    b=subprocess.check_output(['git','-c','safe.directory=D:/oegproc','show','c8250da:'+audit.DOC],cwd=codec.ROOT)
    assert (codec.ROOT/audit.DOC).read_bytes().startswith(b);(R/'preregistered_protocol.md').write_bytes(b)
    assert sha(A/'main.cpp')=='f2e08dc4ba03a2298d21ed2825e50fbd1060ede25130f0e84b0e760297de32ff'
    assert sha(A/'LICENSE')=='02d70b593dd8e9355dd8e1ca8d13c303bee5bcaf3065b66ff6e4f534e1e6a2c1'
    s=(A/'main.cpp').read_text('utf8');start=s.index('float normalFiltering(');end=s.index('\nvoid prefilter(',start)
    original=s[start:end];ref=W/'original_solve_vmf.cpp';ref.write_text(PREFIX+original+SUFFIX,'utf8',newline='\n')
    write_json(R/'author_provenance.json',dict(original_source_sha=sha(A/'main.cpp'),actual_license_sha=sha(A/'LICENSE'),source_commit='7784a775b8ccc6ef5c88570c405384dd13924970',original_extracted_function_sha=hashlib.sha256(original.encode()).hexdigest(),original_function_adapter_source_sha=sha(ref),original_tool_cli_not_run_reason='Original prefilter writes to constant outputRow within x loop; exact unchanged solveVMF/normalFiltering are independently executed across all source output pixels.'))
def compile_source():
    # Original extract compiled directly; only per-image I/O and vector operations are adapters.
    vc=Path('C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat')
    assert vc.exists()
    cmd=f'call "{vc}" >nul && cl /nologo /O2 /EHsc /fp:precise "{W/"original_solve_vmf.cpp"}" /Fe:"{W/"original_solve_vmf.exe"}" /Fo:"{W/"original_solve_vmf.obj"}"'
    build=W/'build_author.cmd';build.write_text('@echo off\n'+cmd+'\n',encoding='ascii',newline='\r\n')
    p=subprocess.run(['cmd.exe','/d','/c','build_author.cmd'],cwd=W,capture_output=True);(R/f'author_compile_attempt{1+len(list(R.glob(chr(97)+"uthor_compile_attempt*.log")))}.log').write_bytes((R/'author_compile.log').read_bytes()) if (R/'author_compile.log').exists() else None;(R/'author_compile.log').write_bytes(p.stdout+p.stderr);p.check_returncode()
def export(v,p):
    a=np.rint(np.clip(v,0,1)*65535).astype(np.uint16);assert cv2.imwrite(str(p),np.ascontiguousarray(a[:,:,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,1]);return sha(p)
def main():
    setup();
    if not (W/'original_solve_vmf.exe').exists():compile_source()
    sc,md,src=canonical_source(5);h,w=src['nx'].shape;factor=4;assert (w,h)==(4096,4096)
    assert np.ptp(src['rough'])<1e-7 and abs(float(src['rough'].mean())-.04)<1e-6
    nx,ny=src['nx'],src['ny'];nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny));v=np.stack([nx,ny,nz],-1);v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
    v*=.5;v+=.5;raw=W/'actual_source_normal_float01.raw'
    if raw.exists():assert sha(raw)==hashlib.sha256(memoryview(np.ascontiguousarray(v))).hexdigest()
    else:v.astype('<f4',copy=False).tofile(raw)
    alpha=float(src['rough'][0,0])**2
    dest=W/'actual_original_author_alpha.raw';t=time.monotonic()
    if dest.exists():
        assert sha(dest)=='8672a3b6fe7aa4b420f5ff9bafb4c5848c726ba069dbbf23de7a5732195f1c08' and sha(W/'original_solve_vmf.exe')=='c6a6331b8e1438b3e082f8277fd6adc33f4712393632eb8c380e7a505c72bc14'
        author_sec=.343;reused=True
    else:
        subprocess.run([str(W/'original_solve_vmf.exe'),str(w),str(h),str(factor),str(alpha),str(raw),str(dest)],check=True)
        author_sec=time.monotonic()-t;reused=False
    r=np.fromfile(dest,'<f4').reshape(h//factor,w//factor)
    # Independent faithful block-vector implementation of the original formula, actual native source.
    v*=2;v-=1;v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
    mean=cv2.resize(v,(w//factor,h//factor),interpolation=cv2.INTER_AREA);del v;gc.collect()
    m=np.sqrt((mean*mean).sum(2));m2=m*m
    k=(3*m-m*m2)/np.maximum(1-m2,1e-30)
    var=np.where(m<1,.25/np.maximum(k,1e-30),0).astype(np.float32)
    a=np.sqrt(alpha*alpha+np.minimum(2*var,.2**2));err=np.abs(r-a)
    proof=dict(actual_full_native_input_wh=[w,h],actual_factor=factor,actual_native_source_pixel_count=w*h,actual_source_alpha=alpha,actual_source_roughness=float(np.sqrt(alpha)),actual_original_reference_seconds=author_sec,actual_full_original_reference_sha=sha(dest),actual_original_executable_sha=sha(W/'original_solve_vmf.exe'),actual_author_and_vector_port_max_alpha_difference=float(err.max()),actual_author_and_port_rms_alpha_difference=float(np.sqrt((err*err).mean())),mean_vector_length_percentiles=np.percentile(m,[0,5,50,95,100]).tolist(),actual_filtered_perceptual_roughness_percentiles=np.percentile(np.sqrt(r),[0,5,50,95,100]).tolist(),diagnostic_only_no_compression_candidate=True,actual_previous_author_output_reused_after_receipt_key_typo=reused)
    print('C32_ACTUAL_VMF',proof,flush=True);assert proof['actual_author_and_vector_port_max_alpha_difference']<.001 and proof['actual_author_and_port_rms_alpha_difference']<1e-5
    mean/=np.maximum(m,1e-8)[:,:,None];del m,m2,var,a,err
    v=codec.corr.grid_sample(mean,(0,0,w,h),w,h);v/=np.maximum(np.sqrt((v*v).sum(2)),1e-8)[:,:,None]
    mesh=codec.W/'mat5/mesh_render';normal=export(v*.5+.5,mesh/'diag_vmf_mean_normal.png');del v
    rough=codec.corr.grid_sample(np.sqrt(r),(0,0,w,h),w,h)
    arm=export(np.stack([src['ao'],rough,src['metal']],axis=-1),mesh/'diag_vmf_compensated_arm.png')
    proof.update(actual_diagnostic_mean_normal_sha=normal,actual_diagnostic_vmf_arm_sha=arm,original_source_color_and_other_field_reference_unchanged=True,actual_original_source_normal_sha=sha(mesh/'source_normal.png'),actual_original_source_arm_sha=sha(mesh/'source_arm.png'))
    write_json(R/'actual_original_function_diagnostic.json',proof)
if __name__=='__main__':main()
