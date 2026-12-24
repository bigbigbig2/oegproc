async ({ shader, records_words, anchor, points, grad_probes }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("A hardware WebGPU adapter is required");
  }
  const device = await adapter.requestDevice();
  try {
    const module = device.createShaderModule({ code: shader + `
      struct PhasorParams {
        anchor_x: i32,
        anchor_y: i32,
        rec_count: u32,
        point_count: u32,
      }
      struct GradProbe {
        gx: i32,
        gy: i32,
        sub_x: f32,
        sub_y: f32,
      }
      @group(0) @binding(0) var<uniform> params: PhasorParams;
      @group(0) @binding(1) var<storage, read> recs: array<MaterialPhasor16>;
      @group(0) @binding(2) var<storage, read> pts: array<vec2<i32>>;
      @group(0) @binding(3) var<storage, read> gprobes: array<GradProbe>;
      @group(0) @binding(4) var<storage, read_write> out_ch: array<f32>;
      @group(0) @binding(5) var<storage, read_write> out_grad: array<f32>;

      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        let anchor_xy = vec2<i32>(params.anchor_x, params.anchor_y);
        if (id.x < params.point_count) {
          let gxy = pts[id.x];
          var acc: array<f32, 9>;
          for (var k = 0u; k < params.rec_count; k++) {
            let sample = material_phasor16_channels(recs[k], anchor_xy, gxy);
            for (var c = 0u; c < 9u; c++) {
              acc[c] += sample[c];
            }
          }
          for (var c = 0u; c < 9u; c++) {
            out_ch[id.x * 9u + c] = acc[c];
          }
        }
        if (id.x < arrayLength(&gprobes) && params.rec_count > 0u) {
          let gp = gprobes[id.x];
          let vg = material_phasor16_kernel_grad(
            recs[0], anchor_xy, vec2<i32>(gp.gx, gp.gy), vec2<f32>(gp.sub_x, gp.sub_y)
          );
          out_grad[id.x * 3u + 0u] = vg.x;
          out_grad[id.x * 3u + 1u] = vg.y;
          out_grad[id.x * 3u + 2u] = vg.z;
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
    const paramData = new ArrayBuffer(16);
    const dv = new DataView(paramData);
    dv.setInt32(0, anchor[0], true);
    dv.setInt32(4, anchor[1], true);
    dv.setUint32(8, records_words.length / 4, true);
    dv.setUint32(12, points.length, true);
    const paramBuf = makeBuf(paramData, GPUBufferUsage.UNIFORM);
    const recBuf = makeBuf(new Uint32Array(records_words.length ? records_words : [0, 0, 0, 0]), GPUBufferUsage.STORAGE);
    const ptBuf = makeBuf(new Int32Array(points.flat()), GPUBufferUsage.STORAGE);

    const gpBytes = new ArrayBuffer(Math.max(1, grad_probes.length) * 16);
    const gpView = new DataView(gpBytes);
    grad_probes.forEach((p, idx) => {
      gpView.setInt32(idx * 16 + 0, p[0], true);
      gpView.setInt32(idx * 16 + 4, p[1], true);
      gpView.setFloat32(idx * 16 + 8, p[2], true);
      gpView.setFloat32(idx * 16 + 12, p[3], true);
    });
    const gpBuf = makeBuf(gpBytes, GPUBufferUsage.STORAGE);

    const chBytes = 4 * 9 * points.length;
    const grBytes = 4 * 3 * Math.max(1, grad_probes.length);
    const outChBuf = device.createBuffer({ size: chBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const outGrBuf = device.createBuffer({ size: grBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readCh = device.createBuffer({ size: chBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const readGr = device.createBuffer({ size: grBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [paramBuf, recBuf, ptBuf, gpBuf, outChBuf, outGrBuf].map((buffer, binding) => ({ binding, resource: { buffer } }))
    });
    const totalThreads = Math.max(points.length, grad_probes.length, 1);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(totalThreads / 64));
    pass.end();
    encoder.copyBufferToBuffer(outChBuf, 0, readCh, 0, chBytes);
    encoder.copyBufferToBuffer(outGrBuf, 0, readGr, 0, grBytes);
    device.queue.submit([encoder.finish()]);
    await Promise.all([readCh.mapAsync(GPUMapMode.READ), readGr.mapAsync(GPUMapMode.READ)]);
    const channels = Array.from(new Float32Array(readCh.getMappedRange()));
    const grads = Array.from(new Float32Array(readGr.getMappedRange())).slice(0, grad_probes.length * 3);
    readCh.unmap();
    readGr.unmap();
    return { channels, grads, adapter: adapter.info.description, vendor: adapter.info.vendor };
  } finally {
    device.destroy();
  }
}
