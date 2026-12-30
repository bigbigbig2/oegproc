"""Synthetic CPU/C++ qualification; WebGPU is an explicitly scheduled mode."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="2"
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"src"))
from oegproc.paths import TMP_GPU_PROBES_DIR
from stable_noise import MAX_POINTS, MAX_CONFIGS, evaluate_numpy, pack_queries, sample_torch, verify_upstream

HERE=Path(__file__).resolve().parent
OUTPUT=TMP_GPU_PROBES_DIR/"k2_scene_capacity_20261230/stable_noise_qualification"


def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def write(name,value):
    (OUTPUT/name).write_bytes((json.dumps(value,indent=2,allow_nan=False)+"\n").encode())


def run(command,timeout=60,env=None):
    started=time.monotonic()
    result=subprocess.run([str(x) for x in command],capture_output=True,text=True,timeout=timeout,env=env)
    return {"command":[str(x) for x in command],"exit_code":result.returncode,
            "stdout":result.stdout,"stderr":result.stderr,"seconds":time.monotonic()-started}


def corpus():
    rng=np.random.default_rng(20261230)
    configs=[[4096,2048,3,0,16,3,-5,21], [4096,4096,7,0,128,0,0,128],
             [4096,4096,7,0,0,128,128,0], [2048,2048,0,0,127,1,126,1],
             [2048,2048,0,0,1,0,0,1], [4096,2048,7,0,-128,0,0,128]]
    while len(configs)<70:
        b=[]
        for _ in range(2):
            a=int(rng.integers(-128,129));remaining=128-abs(a)
            b.extend([a,int(rng.integers(-remaining,remaining+1))])
        if b[0]*b[3]-b[1]*b[2]:
            configs.append([int(rng.choice([2048,4096])),int(rng.choice([2048,4096])),int(rng.integers(0,8)),0,*b])
    configs=np.asarray(configs,dtype=np.int32)
    yy,xx=np.mgrid[-16:304,-16:304]
    base=pack_queries(np.column_stack([xx.ravel(),yy.ravel()]),np.uint32(0x31415926))
    shifted=pack_queries(np.column_stack([xx.ravel()+4096,yy.ravel()-2048]),np.uint32(0x31415926))
    queries=[base,shifted]
    for index,c in enumerate(configs):
        xy=rng.integers(-(2**31),2**31,size=(32,2),dtype=np.int64)
        xy[:8]=[[0,0],[-1,-1],[c[0]-1,c[1]-1],[c[0],c[1]],[-c[0],-c[1]],
                [-(2**31),2**31-1],[2**31-1,-(2**31)],[1,-2049]]
        seeds=rng.integers(0,2**32,size=32,dtype=np.uint32)
        seeds[:4]=[0,1,2**31,2**32-1]
        queries.append(pack_queries(xy,seeds,index))
    return np.concatenate(queries),configs


def fixture(path,queries,configs):
    path.write_bytes(struct.pack("<8sII",b"OEGSNQ01",len(queries),len(configs))+configs.astype("<i4").tobytes()+queries.astype("<u4").tobytes())


def compiler():
    installation=Path(os.environ.get("ProgramFiles(x86)","C:/Program Files (x86)"))/"Microsoft Visual Studio/2022/BuildTools"
    setup=installation/"VC/Auxiliary/Build/vcvars64.bat"
    executable=OUTPUT/"stable_noise_reference.exe"
    batch=OUTPUT/"build_reference.cmd"
    command=(f'call "{setup}" >nul && cl.exe /nologo /std:c++20 /W4 /WX /O2 /fp:strict /EHsc '
             f'"{HERE/"stable_noise_reference.cpp"}" /Fe:"{executable}" /Fo:"{OUTPUT/"stable_noise_reference.obj"}"')
    batch.write_bytes(("@echo off\r\n"+command+"\r\n").encode("utf8"))
    info=run(["cmd.exe","/d","/c",batch])
    info["compiler_command"]=command
    write("cpp_build.json",info)
    if info["exit_code"]:raise RuntimeError(json.dumps(info))
    return executable,info


def bridge_check(config):
    import torch
    torch.set_num_threads(2)
    xy=np.asarray([[-11,41],[100,331],[2047,4095],[81,-93]],dtype=np.int64)
    seeds=np.asarray([0,1,2**31,2**32-1],dtype=np.int64)
    q=pack_queries(xy,seeds)
    words,details=evaluate_numpy(q,config[None,:],details=True)
    matrix0=config[4:].reshape(2,2).astype(np.float64)/16
    points=torch.tensor(xy,dtype=torch.float64,requires_grad=True)
    matrix=torch.tensor(matrix0,dtype=torch.float64,requires_grad=True)
    actual=sample_torch(points,torch.tensor(seeds),int(config[0]),int(config[1]),int(config[2]),matrix)
    expected=np.ascontiguousarray(words[:,[6,7,4,5]]).view(np.float32)
    forward_exact=np.array_equal(actual.detach().numpy().view(np.uint32),expected.view(np.uint32))
    weights=np.asarray([[.25,-.5,.75,1.0]]*len(points))
    (actual*torch.tensor(weights)).sum().backward()

    def relaxed(coordinates,shadow):
        b=config[4:].reshape(2,2)+16*(shadow-matrix0)
        wrapped=details["wrapped"]+(coordinates-xy)
        p2=2*wrapped+1-config[:2]
        z=(p2 @ b.T)*(2**int(config[2])/4096)
        low=(details["N"]-2048)//4096
        f=z-.5-low;fx,fy=f[:,0],f[:,1]
        a,h,j,d=details["corners"].T.astype(np.float64)
        val=(a*(1-fx)+h*fx)*(1-fy)+(j*(1-fx)+d*fx)*fy
        gx=(h-a)*(1-fy)+(d-j)*fy;gy=(j-a)*(1-fx)+(d-h)*fx
        features=np.column_stack([val*0,val*2**-15-1,(np.column_stack([gx,gy])@b)*2**-24])
        return float((features*weights).sum())

    step=1e-5
    finite_coordinates=np.zeros_like(xy,dtype=np.float64)
    for index in np.ndindex(xy.shape):
        plus,minus=xy.astype(np.float64),xy.astype(np.float64)
        plus[index]+=step;minus[index]-=step
        finite_coordinates[index]=(relaxed(plus,matrix0)-relaxed(minus,matrix0))/(2*step)
    finite_matrix=np.zeros((2,2))
    for index in np.ndindex((2,2)):
        plus,minus=matrix0.copy(),matrix0.copy();plus[index]+=step;minus[index]-=step
        finite_matrix[index]=(relaxed(xy,plus)-relaxed(xy,minus))/(2*step)
    coordinate_error=float(np.max(np.abs(points.grad.numpy()-finite_coordinates)))
    matrix_error=float(np.max(np.abs(matrix.grad.numpy()-finite_matrix)))
    return {"torch_version":torch.__version__,"device":"cpu","fixed_forward_float_bits_exact":forward_exact,
            "relaxed_coordinate_finite_difference_max_error":coordinate_error,
            "relaxed_matrix_STE_finite_difference_max_error":matrix_error,
            "finite_difference_step":step,
            "scope":"Finite differences are of a held-corner continuous proxy, not of the discrete forward; period/hash changes are excluded",
            "pass":forward_exact and coordinate_error<1e-6 and matrix_error<1e-5}


def cpu_main():
    started=time.monotonic();OUTPUT.mkdir(parents=True,exist_ok=True)
    queries,configs=corpus()
    expected,details=evaluate_numpy(queries,configs,details=True)
    fixture(OUTPUT/"cases.bin",queries,configs)
    (OUTPUT/"numpy_result.bin").write_bytes(expected.astype("<u4").tobytes())
    executable,build=compiler()
    execution=run([executable,OUTPUT/"cases.bin",OUTPUT/"cpp_result.bin"])
    if execution["exit_code"]:raise RuntimeError(json.dumps(execution))
    actual=np.fromfile(OUTPUT/"cpp_result.bin",dtype="<u4").reshape(-1,8)
    if actual.shape!=expected.shape:raise ValueError("C++ result shape mismatch")
    differences=np.count_nonzero(actual!=expected,axis=0)
    reference_window=actual[:102400].reshape(320,320,8)
    windows=[]
    for dy,dx in ((0,0),(0,32),(32,0),(32,32)):
        yy,xx=np.mgrid[-16+dy:-16+dy+288,-16+dx:-16+dx+288]
        page=evaluate_numpy(pack_queries(np.column_stack([xx.ravel(),yy.ravel()]),np.uint32(0x31415926)),configs)
        windows.append({"origin":[-16+dx,-16+dy],"mismatched_words":int(np.count_nonzero(page.reshape(288,288,8)!=reference_window[dy:dy+288,dx:dx+288])),
                        "sha256":hashlib.sha256(page.tobytes()).hexdigest()})
    rejection=[]
    bads=[]
    for column,value in ((0,64),(1,0),(2,8),(3,1),(4,129)):
        bad=configs[:1].copy();bad[0,column]=value;bads.append(bad)
    singular=configs[:1].copy();singular[0,4:]=[16,0,16,0];bads.append(singular)
    for index,bad in enumerate(bads):
        q=queries[:1].copy();q[:,3]=0
        try:evaluate_numpy(q,bad);python_rejected=False
        except ValueError:python_rejected=True
        path=OUTPUT/f"invalid_{index:02d}.bin";fixture(path,q,bad)
        result=run([executable,path,OUTPUT/f"invalid_{index:02d}_output.bin"])
        rejection.append({"case":index,"numpy_rejected":python_rejected,"cpp_exit_code":result["exit_code"],"stderr":result["stderr"]})
    bridge=bridge_check(configs[0])
    report={"schema":"OEG_STABLE_INTEGER_NOISE_CPU_QUALIFICATION_V1","protocol_commit":"443fc2d",
            "source_files":{name:sha(HERE/name) for name in ("stable_noise.py","stable_noise_qualification.py","stable_noise_reference.cpp","stable_noise.wgsl")},
            "upstream":verify_upstream(),
            "query_words":["native_x_i32_bits","native_y_i32_bits","seed_u32","configuration_index"],
            "config_words":["W","H","octave","reserved_zero","B00","B01","B10","B11"],
            "result_words":["nearest_U16","bilinear_U16","dgrid_x_i32_bits","dgrid_y_i32_bits","dNative_x_F32_bits","dNative_y_F32_bits","center_nearest_F32_bits","center_bilinear_F32_bits"],
            "points":len(queries),"configurations":len(configs),"limits":{"max_points":MAX_POINTS,"max_configs":MAX_CONFIGS,"shader_bindings":4},
            "cpp_build":build,"cpp_execution":execution,"numpy_cpp_word_mismatches":differences.tolist(),
            "periodic_pair_mismatches":int(np.count_nonzero(actual[:102400]!=actual[102400:204800])),
            "independent_windows":windows,"rejections":rejection,"torch_proxy":bridge,
            "maximum_abs_normalized_derivative_numerator":int(np.abs(details["native_numerator"]).max()),
            "determinant_one_query_count":int(np.count_nonzero(np.abs(details["period_determinant"])==1)),
            "wgsl_status":"NOT_RUN_AWAITING_AUTHORIZED_GPU_SLOT",
            "scope":"Synthetic operator only; no material fit, quality, compression gain, production ABI or target performance qualification",
            "seconds":time.monotonic()-started}
    passed=not differences.any() and report["periodic_pair_mismatches"]==0 and all(x["mismatched_words"]==0 for x in windows) and all(x["numpy_rejected"] and x["cpp_exit_code"]!=0 for x in rejection) and bridge["pass"]
    report["status"]="CPU_CPP_FIXED_FORWARD_AND_PROXY_CHECKS_PASS" if passed else "CPU_CPP_CHECK_FAILURE"
    report["artifacts"]=[{"file":path.name,"bytes":path.stat().st_size,"sha256":sha(path)} for path in OUTPUT.iterdir() if path.is_file() and path.name not in {"cpu_report.json","wgsl_report.json"}]
    write("cpu_report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in {"upstream","artifacts","cpp_build","rejections"}},indent=2))


def wgsl_main():
    # This entry is executed only after the root schedules the shared GPU lock.
    from oegproc.bc_tail import gpu_lock
    import wgpu
    raw=(OUTPUT/"cases.bin").read_bytes();_,count,config_count=struct.unpack_from("<8sII",raw)
    if not 1<=count<=MAX_POINTS or not 1<=config_count<=MAX_CONFIGS:raise ValueError("fixture resource bound")
    configurations=raw[16:16+config_count*32];queries=raw[16+config_count*32:]
    if len(queries)!=count*16:raise ValueError("fixture extent")
    started=time.monotonic()
    with gpu_lock("oegproc-stable-integer-periodic-noise-wgsl",timeout_sec=5):
        adapter=wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        device=adapter.request_device_sync()
        module=device.create_shader_module(code=(HERE/"stable_noise.wgsl").read_text(encoding="utf8"))
        pipeline=device.create_compute_pipeline(layout="auto",compute={"module":module,"entry_point":"main"})
        buffers=[device.create_buffer_with_data(data=queries,usage=wgpu.BufferUsage.STORAGE),
                 device.create_buffer_with_data(data=configurations,usage=wgpu.BufferUsage.STORAGE),
                 device.create_buffer(size=count*32,usage=wgpu.BufferUsage.STORAGE|wgpu.BufferUsage.COPY_SRC),
                 device.create_buffer_with_data(data=struct.pack("<4I",count,config_count,0,0),usage=wgpu.BufferUsage.UNIFORM)]
        group=device.create_bind_group(layout=pipeline.get_bind_group_layout(0),entries=[{"binding":i,"resource":{"buffer":b,"offset":0,"size":b.size}} for i,b in enumerate(buffers)])
        encoder=device.create_command_encoder();compute=encoder.begin_compute_pass()
        compute.set_pipeline(pipeline);compute.set_bind_group(0,group);compute.dispatch_workgroups((count+63)//64);compute.end()
        device.queue.submit([encoder.finish()])
        output=bytes(device.queue.read_buffer(buffers[2]))
        (OUTPUT/"wgsl_result.bin").write_bytes(output)
        expected=np.fromfile(OUTPUT/"numpy_result.bin",dtype="<u4").reshape(-1,8)
        actual=np.frombuffer(output,dtype="<u4").reshape(-1,8)
        mismatches=np.count_nonzero(actual!=expected,axis=0)
        report={"schema":"OEG_STABLE_INTEGER_NOISE_WGSL_QUALIFICATION_V1","protocol_commit":"443fc2d",
                "cpu_report_sha256":sha(OUTPUT/"cpu_report.json"),
                "shader_sha256":sha(HERE/"stable_noise.wgsl"),
                "adapter":dict(adapter.info),"wgpu_version":wgpu.__version__,"points":count,
                "word_mismatches_by_field":mismatches.tolist(),"result_sha256":sha(OUTPUT/"wgsl_result.bin"),
                "logical_gpu_buffer_B":sum(b.size for b in buffers),"seconds":time.monotonic()-started,
                "status":"CPU_CPP_WGSL_FLOAT_BITS_EXACT" if not mismatches.any() else "WGSL_MISMATCH",
                "scope":"Synthetic forward only; no source fitting, PBR, target performance or production certification"}
        write("wgsl_report.json",report);print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--wgsl",action="store_true")
    args=parser.parse_args();wgsl_main() if args.wgsl else cpu_main()
