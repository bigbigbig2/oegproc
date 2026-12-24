async ({ shader, records, xy }) => {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter) {
    throw new Error("A hardware WebGPU adapter is required");
  }
  const device = await adapter.requestDevice();
  try {
    const module = device.createShaderModule({ code: shader + `
      @group(0) @binding(0) var<storage, read> bands: array<MaterialBand32>;
      @group(0) @binding(1) var<storage, read> points: array<vec2<i32>>;
      @group(0) @binding(2) var<storage, read_write> values: array<f32>;
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= arrayLength(&points)) { return; }
        var sum: array<f32, 9>;
        for (var band = 0u; band < arrayLength(&bands); band++) {
          let sample = material_band32(bands[band], points[id.x]);
          for (var channel = 0u; channel < 9u; channel++) {
            sum[channel] += sample[channel];
          }
        }
        for (var channel = 0u; channel < 9u; channel++) {
          values[id.x * 9u + channel] = sum[channel];
        }
      }` });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter(item => item.type === "error");
    if (errors.length) throw new Error(errors.map(item => item.message).join("\n"));
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto", compute: { module, entryPoint: "main" }
    });
    const input = data => {
      const buffer = device.createBuffer({
        size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const bands = input(new Uint32Array(records));
    const points = input(new Int32Array(xy.flat()));
    const size = 4 * 9 * xy.length;
    const values = device.createBuffer({
      size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const readback = device.createBuffer({
      size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [bands, points, values].map((buffer, binding) => ({ binding, resource: { buffer } }))
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(xy.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(values, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = Array.from(new Float32Array(readback.getMappedRange()));
    readback.unmap();
    return { result, adapter: adapter.info.description, vendor: adapter.info.vendor };
  } finally {
    device.destroy();
  }
}
