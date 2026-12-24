async ({ shader, payload_b64, latent_words, seed, rough_bin, xy }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("A hardware WebGPU adapter is required");
  }
  const device = await adapter.requestDevice();
  try {
    const module = device.createShaderModule({ code: shader + `
      struct PriorDispatchParams {
        latent: MaterialLatent64,
        seed: u32,
        rough_bin: u32,
        point_count: u32,
        pad: u32,
      }
      @group(0) @binding(1) var<uniform> params: PriorDispatchParams;
      @group(0) @binding(2) var<storage, read> points: array<vec2<i32>>;
      @group(0) @binding(3) var<storage, read_write> values: array<f32>;

      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= params.point_count) { return; }
        let sample = material_prior_v2_eval(params.latent, params.seed, params.rough_bin, points[id.x]);
        for (var ch = 0u; ch < 9u; ch++) {
          values[id.x * 9u + ch] = sample[ch];
        }
      }` });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(item => item.type === "error");
    if (errors.length) throw new Error(errors.map(item => item.message).join("\n"));
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module, entryPoint: "main" }
    });

    const rawBin = Uint8Array.from(atob(payload_b64), ch => ch.charCodeAt(0));
    const makeBuffer = (data, usage) => {
      const buffer = device.createBuffer({
        size: Math.max(16, Math.ceil(data.byteLength / 4) * 4),
        usage: usage | GPUBufferUsage.COPY_DST
      });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };

    const payloadBuffer = makeBuffer(rawBin, GPUBufferUsage.STORAGE);
    const paramWords = new Uint32Array(20);
    paramWords.set(latent_words.slice(0, 16), 0);
    paramWords[16] = seed >>> 0;
    paramWords[17] = rough_bin >>> 0;
    paramWords[18] = xy.length >>> 0;
    paramWords[19] = 0;
    const paramBuffer = makeBuffer(paramWords, GPUBufferUsage.UNIFORM);
    const pointsBuffer = makeBuffer(new Int32Array(xy.flat()), GPUBufferUsage.STORAGE);

    const outBytes = 4 * 9 * xy.length;
    const valuesBuffer = device.createBuffer({
      size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const readback = device.createBuffer({
      size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [payloadBuffer, paramBuffer, pointsBuffer, valuesBuffer].map((buffer, binding) => ({
        binding, resource: { buffer }
      }))
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(xy.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(valuesBuffer, 0, readback, 0, outBytes);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = Array.from(new Float32Array(readback.getMappedRange()));
    readback.unmap();
    return { result, adapter: adapter.info.description, vendor: adapter.info.vendor };
  } finally {
    device.destroy();
  }
}
