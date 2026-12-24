async ({ shader, words, stream_bytes, xy }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("A hardware WebGPU adapter is required");
  }
  const device = await adapter.requestDevice();
  try {
    const module = device.createShaderModule({ code: shader + `
      struct SupportMeta {
        stream_bytes: u32,
        point_count: u32,
      }
      @group(0) @binding(0) var<storage, read> stream_buf: MaterialSupportS0;
      @group(0) @binding(1) var<uniform> params: SupportMeta;
      @group(0) @binding(2) var<storage, read> points: array<vec2<f32>>;
      @group(0) @binding(3) var<storage, read_write> values: array<f32>;

      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= params.point_count) { return; }
        let sample = material_support_s0(stream_buf, params.stream_bytes, points[id.x]);
        values[id.x * 3u + 0u] = sample.x;
        values[id.x * 3u + 1u] = sample.y;
        values[id.x * 3u + 2u] = sample.z;
      }` });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(item => item.type === "error");
    if (errors.length) throw new Error(errors.map(item => item.message).join("\n"));
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module, entryPoint: "main" }
    });
    const makeBuffer = (data, usage) => {
      const buffer = device.createBuffer({
        size: Math.max(16, Math.ceil(data.byteLength / 4) * 4),
        usage: usage | GPUBufferUsage.COPY_DST
      });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const paddedWords = new Uint32Array(80);
    paddedWords.set(words.slice(0, 80));
    const streamBuffer = makeBuffer(paddedWords, GPUBufferUsage.STORAGE);
    const metaBuffer = makeBuffer(new Uint32Array([stream_bytes, xy.length, 0, 0]), GPUBufferUsage.UNIFORM);
    const pointsBuffer = makeBuffer(new Float32Array(xy.flat()), GPUBufferUsage.STORAGE);
    const outBytes = 4 * 3 * xy.length;
    const valuesBuffer = device.createBuffer({
      size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const readback = device.createBuffer({
      size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [streamBuffer, metaBuffer, pointsBuffer, valuesBuffer].map((buffer, binding) => ({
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
