async ({ shader, moment_words, moment_probes, edges_words, origin, halo_probes }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("A hardware WebGPU adapter is required");
  }
  const device = await adapter.requestDevice();
  try {
    const module = device.createShaderModule({ code: shader + `
      struct S3Params {
        origin_x: i32,
        origin_y: i32,
        moment_count: u32,
        halo_count: u32,
      }
      struct MomentProbe {
        lx: f32,
        ly: f32,
        sdf: f32,
        rough: f32,
        q00: f32,
        q01: f32,
        q10: f32,
        q11: f32,
      }
      struct HaloProbe {
        lx: i32,
        ly: i32,
        pad0: i32,
        pad1: i32,
        interior: array<f32, 9>,
        pad2: f32,
        pad3: f32,
        pad4: f32,
      }
      @group(0) @binding(0) var<uniform> params: S3Params;
      @group(0) @binding(1) var<storage, read> moments: array<MaterialSlopeMoment16>;
      @group(0) @binding(2) var<storage, read> mprobes: array<MomentProbe>;
      @group(0) @binding(3) var<storage, read> edges: array<MaterialCanonicalEdge32>;
      @group(0) @binding(4) var<storage, read> hprobes: array<HaloProbe>;
      @group(0) @binding(5) var<storage, read_write> out_moments: array<f32>;
      @group(0) @binding(6) var<storage, read_write> out_halo: array<f32>;

      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x < arrayLength(&mprobes)) {
          let mp = mprobes[id.x];
          var w_sum = 0.0;
          var acc_mu = vec2<f32>(0.0, 0.0);
          var acc_m = vec3<f32>(0.0, 0.0, 0.0);
          var acc_kr = 0.0;
          for (var i = 0u; i < params.moment_count; i++) {
            let rec = moments[i];
            let ex = f32(s3_signed16(rec.words[0] & 65535u)) * (1.0 / 4096.0);
            let ey = f32(s3_signed16(rec.words[0] >> 16u)) * (1.0 / 4096.0);
            let exx = f32(rec.words[1] & 65535u) * (1.0 / 1024.0);
            let exy = f32(s3_signed16(rec.words[1] >> 16u)) * (1.0 / 1024.0);
            let eyy = f32(rec.words[2] & 65535u) * (1.0 / 1024.0);
            let cx_q8 = (rec.words[2] >> 16u) & 255u;
            let cy_q8 = (rec.words[2] >> 24u) & 255u;
            let rspec = rec.words[3] & 255u;
            let rq8 = (rec.words[3] >> 8u) & 255u;
            let wq8 = (rec.words[3] >> 16u) & 255u;
            let w = s3_lobe_weight(cx_q8, cy_q8, rspec, wq8, vec2<f32>(mp.lx, mp.ly), mp.sdf);
            if (w > 0.0) {
              w_sum += w;
              acc_mu += vec2<f32>(w * ex, w * ey);
              acc_m += vec3<f32>(w * exx, w * exy, w * eyy);
              acc_kr += w * (f32(rq8) * (1.0 / 255.0));
            }
          }
          let res = material_eval_slope_moment_finalize(
            w_sum, acc_mu, acc_m, acc_kr, mp.rough, vec4<f32>(mp.q00, mp.q01, mp.q10, mp.q11)
          );
          for (var j = 0u; j < 5u; j++) {
            out_moments[id.x * 5u + j] = res[j];
          }
        }
        if (id.x < params.halo_count) {
          let hp = hprobes[id.x];
          let res_h = material_eval_canonical_halo_s3(
            edges[0], edges[1], edges[2], edges[3],
            vec2<i32>(params.origin_x, params.origin_y),
            vec2<i32>(hp.lx, hp.ly),
            hp.interior
          );
          for (var c = 0u; c < 9u; c++) {
            out_halo[id.x * 9u + c] = res_h[c];
          }
        }
      }` });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(item => item.type === "error");
    if (errors.length) throw new Error(errors.map(item => item.message).join("\n"));
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module, entryPoint: "main" }
    });
    const makeBuf = (data, usage) => {
      const byteLength = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
      const buffer = device.createBuffer({ size: byteLength, usage: usage | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const paramBytes = new ArrayBuffer(16);
    const pdv = new DataView(paramBytes);
    pdv.setInt32(0, origin[0], true);
    pdv.setInt32(4, origin[1], true);
    pdv.setUint32(8, moment_words.length / 4, true);
    pdv.setUint32(12, halo_probes.length, true);
    const paramBuf = makeBuf(paramBytes, GPUBufferUsage.UNIFORM);

    const momBuf = makeBuf(new Uint32Array(moment_words.length ? moment_words : [0, 0, 0, 0]), GPUBufferUsage.STORAGE);
    const mpBuf = makeBuf(new Float32Array(moment_probes.flat()), GPUBufferUsage.STORAGE);
    const edgBuf = makeBuf(new Uint32Array(edges_words), GPUBufferUsage.STORAGE);

    const hpBytes = new ArrayBuffer(Math.max(1, halo_probes.length) * 64);
    const hdv = new DataView(hpBytes);
    halo_probes.forEach((hp, idx) => {
      const base = idx * 64;
      hdv.setInt32(base + 0, hp.lx, true);
      hdv.setInt32(base + 4, hp.ly, true);
      for (let c = 0; c < 9; c++) {
        hdv.setFloat32(base + 16 + c * 4, hp.interior[c], true);
      }
    });
    const hpBuf = makeBuf(hpBytes, GPUBufferUsage.STORAGE);

    const outMomBytes = 4 * 5 * moment_probes.length;
    const outHaloBytes = 4 * 9 * halo_probes.length;
    const outMomBuf = device.createBuffer({ size: outMomBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const outHaloBuf = device.createBuffer({ size: outHaloBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readMom = device.createBuffer({ size: outMomBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const readHalo = device.createBuffer({ size: outHaloBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [paramBuf, momBuf, mpBuf, edgBuf, hpBuf, outMomBuf, outHaloBuf].map((buffer, binding) => ({ binding, resource: { buffer } }))
    });
    const total = Math.max(moment_probes.length, halo_probes.length, 1);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(total / 64));
    pass.end();
    encoder.copyBufferToBuffer(outMomBuf, 0, readMom, 0, outMomBytes);
    encoder.copyBufferToBuffer(outHaloBuf, 0, readHalo, 0, outHaloBytes);
    device.queue.submit([encoder.finish()]);
    await Promise.all([readMom.mapAsync(GPUMapMode.READ), readHalo.mapAsync(GPUMapMode.READ)]);
    const moments_out = Array.from(new Float32Array(readMom.getMappedRange()));
    const halo_out = Array.from(new Float32Array(readHalo.getMappedRange()));
    readMom.unmap();
    readHalo.unmap();
    return { moments_out, halo_out, adapter: adapter.info.description, vendor: adapter.info.vendor };
  } finally {
    device.destroy();
  }
}
