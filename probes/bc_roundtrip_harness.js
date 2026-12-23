// WebGPU BC7 (Mode 4/5/6 + LSQ) & BC5 Hardware Encode, Timestamp & TextureReadback Harness.
// Emits 12x 144x144 BC7/BC5 physical pages (248,832 B) per 288x288 macroblock (4 quadrants x 3 planes).
async ({ tail, inputs, measure_timing = true, timing_rounds = 24, timing_warmup = 3 }) => {
  const gl = document.createElement("canvas").getContext("webgl2", { powerPreference: "high-performance" });
  const debug = gl?.getExtension("WEBGL_debug_renderer_info");
  const webglRenderer = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info.isFallbackAdapter || !adapter.features.has("texture-compression-bc")) {
    throw new Error("A hardware WebGPU adapter supporting texture-compression-bc is required");
  }
  const hasTimestamp = adapter.features.has("timestamp-query");
  if (measure_timing && !hasTimestamp) {
    throw new Error("Hardware timestamp-query feature is required for GPU timing measurement");
  }
  const reqFeatures = ["texture-compression-bc", ...(hasTimestamp ? ["timestamp-query"] : [])];
  const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
  device.pushErrorScope("validation");

  const edge = 144, pages = 4, planeBytes = 36 * 36 * 16;
  const memberCount = pages * edge * edge * 9;
  const buf = (size, usage) => device.createBuffer({ size, usage });
  const raw = buf(memberCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const encoded = buf(pages * 3 * planeBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const pixels = buf(memberCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const readback = buf(pixels.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);

  const encode = await device.createComputePipelineAsync({
    layout: "auto",
    compute: {
      entryPoint: "main",
      module: device.createShaderModule({
        code: `
      @group(0) @binding(0) var<storage,read> source: array<f32>;
      @group(0) @binding(1) var<storage,read_write> bc_out: array<vec4<u32>>;
      var<workgroup> wg_blk_tex: array<f32,576>;
      @compute @workgroup_size(8,8)
      fn main(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_id) lid3: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
        let xy = wid.xy * 8u + lid3.xy;
        let base = ((wid.z * 144u + xy.y) * 144u + xy.x) * 9u;
        let bc_r = source[base]; let bc_g = source[base+1u]; let bc_b = source[base+2u];
        let nx_01 = source[base+3u]; let ny_01 = source[base+4u];
        let ao_01 = source[base+5u]; let rgh_01 = source[base+6u];
        let met_01 = source[base+7u]; let aux_01 = source[base+8u];
        ${tail}
    `
      })
    }
  });

  const textures = ["bc7-rgba-unorm", "bc5-rg-unorm", "bc7-rgba-unorm"].map(format =>
    device.createTexture({
      format,
      size: [edge, edge, pages],
      mipLevelCount: 2,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING
    })
  );
  const linear = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  const options = buf(4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

  const decode = await device.createComputePipelineAsync({
    layout: "auto",
    compute: {
      entryPoint: "main",
      module: device.createShaderModule({
        code: `
      @group(0) @binding(0) var color: texture_2d_array<f32>;
      @group(0) @binding(1) var normal: texture_2d_array<f32>;
      @group(0) @binding(2) var orm: texture_2d_array<f32>;
      @group(0) @binding(3) var<storage,read_write> output: array<f32>;
      @group(0) @binding(4) var linearSampler: sampler;
      @group(0) @binding(5) var<uniform> mode: u32;
      @compute @workgroup_size(8,8)
      fn main(@builtin(global_invocation_id) p: vec3<u32>) {
        let xy = vec2<i32>(p.xy);
        let level = i32(mode >> 1u);
        let xyMip = xy >> vec2<u32>(u32(level));
        var c = textureLoad(color, xyMip, i32(p.z), level);
        var n = textureLoad(normal, xyMip, i32(p.z), level);
        var m = textureLoad(orm, xyMip, i32(p.z), level);
        if (mode == 1u) {
          let uv = (vec2<f32>(xy) + 1.0) / 144.0;
          c = textureSampleLevel(color, linearSampler, uv, i32(p.z), 0.0);
          n = textureSampleLevel(normal, linearSampler, uv, i32(p.z), 0.0);
          m = textureSampleLevel(orm, linearSampler, uv, i32(p.z), 0.0);
        }
        let base = ((p.z * 144u + p.y) * 144u + p.x) * 9u;
        output[base] = c.r; output[base+1u] = c.g; output[base+2u] = c.b;
        output[base+3u] = n.r; output[base+4u] = n.g;
        output[base+5u] = m.r; output[base+6u] = m.g; output[base+7u] = m.b;
        output[base+8u] = c.a;
      }
    `
      })
    }
  });

  function decodeB64Bytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function encodeB64Bytes(bytes) {
    const parts = [];
    for (let i = 0; i < bytes.length; i += 16384) {
      parts.push(String.fromCharCode(...bytes.subarray(i, i + 16384)));
    }
    return btoa(parts.join(""));
  }

  function uploadSource(input) {
    if (input.raw_f32) {
      const fBytes = decodeB64Bytes(input.raw_f32);
      if (fBytes.byteLength !== memberCount * 4) throw new Error("Invalid float32 page input");
      device.queue.writeBuffer(raw, 0, fBytes);
    } else {
      const uBytes = decodeB64Bytes(input.raw);
      if (uBytes.length !== memberCount) throw new Error("Invalid uint8 page input");
      const f32 = new Float32Array(memberCount);
      for (let i = 0; i < memberCount; i++) f32[i] = uBytes[i] / 255.0;
      device.queue.writeBuffer(raw, 0, f32);
    }
  }

  async function runDispatch(pipeline, resources, result) {
    const entries = resources.map((resource, binding) => ({ binding, resource }));
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(18, 18, pages);
    pass.end();
    cmd.copyBufferToBuffer(result, 0, readback, 0, result.size);
    device.queue.submit([cmd.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = new Uint8Array(readback.getMappedRange().slice(0, result.size));
    readback.unmap();
    return data;
  }

  async function compressInput(input) {
    const refs = (input.references || []).map(decodeB64Bytes);
    if (input.skip_tail_encode) {
      return refs;
    }
    uploadSource(input);
    const fast = await runDispatch(encode, [{ buffer: raw }, { buffer: encoded }], encoded);
    return [fast, ...refs];
  }

  const results = [];
  for (const input of inputs) {
    const modes = await compressInput(input);
    const mips = input.mip ? await compressInput(input.mip) : null;
    const decoded = [], filtered = [], mip1 = [];
    for (const [index, blocks] of modes.entries()) {
      if (blocks.length !== encoded.size) throw new Error("Invalid BC length: " + blocks.length);
      for (let page = 0; page < pages; page++) {
        textures.forEach((texture, plane) => {
          device.queue.writeTexture(
            { texture, origin: [0, 0, page] },
            blocks,
            { offset: (page * 3 + plane) * planeBytes, bytesPerRow: 576 },
            [edge, edge, 1]
          );
          if (mips) {
            device.queue.writeTexture(
              { texture, mipLevel: 1, origin: [0, 0, page] },
              mips[index],
              { offset: (page * 3 + plane) * planeBytes, bytesPerRow: 576 },
              [72, 72, 1]
            );
          }
        });
      }
      const views = textures.map(t => t.createView({ dimension: "2d-array" }));
      for (const [mode, target] of [decoded, filtered, mip1].entries()) {
        if (mode && !mips) continue;
        device.queue.writeBuffer(options, 0, new Uint32Array([mode]));
        target.push(encodeB64Bytes(await runDispatch(decode, [...views, { buffer: pixels }, linear, { buffer: options }], pixels)));
      }
    }
    results.push({
      name: input.name || null,
      blocks: modes.length ? encodeB64Bytes(modes[0]) : null,
      mipBlocks: mips && mips.length ? encodeB64Bytes(mips[0]) : null,
      decoded,
      filtered,
      mip1
    });
  }

  const timing = { has_timestamp_query: hasTimestamp, cases: [] };
  if (measure_timing && hasTimestamp) {
    const timingQuerySet = device.createQuerySet({ type: "timestamp", count: 2 });
    const timingResolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const timingRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const group = device.createBindGroup({
      layout: encode.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: raw } }, { binding: 1, resource: { buffer: encoded } }]
    });
    for (const input of inputs) {
      if (input.skip_tail_encode) continue;
      uploadSource(input);
      const samples = [];
      for (let round = 0; round < timing_rounds; round++) {
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass({
          timestampWrites: { querySet: timingQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
        });
        pass.setPipeline(encode);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(18, 18, pages);
        pass.end();
        enc.resolveQuerySet(timingQuerySet, 0, 2, timingResolve, 0);
        enc.copyBufferToBuffer(timingResolve, 0, timingRead, 0, 16);
        device.queue.submit([enc.finish()]);
        await timingRead.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(timingRead.getMappedRange().slice(0, 16));
        timingRead.unmap();
        if (round >= timing_warmup) samples.push(Number(ns[1] - ns[0]) / 1e6);
      }
      const sorted = samples.slice().sort((a, b) => a - b);
      const pct = q => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
      timing.cases.push({
        name: input.name || "unnamed",
        samples_ms: samples,
        p50_ms: pct(0.50),
        p90_ms: pct(0.90),
        p95_ms: pct(0.95),
        min_ms: sorted[0],
        max_ms: sorted[sorted.length - 1]
      });
    }
    timingResolve.destroy();
    timingRead.destroy();
    timingQuerySet.destroy();
  }

  raw.destroy();
  encoded.destroy();
  pixels.destroy();
  readback.destroy();
  options.destroy();
  textures.forEach(t => t.destroy());

  const error = await device.popErrorScope();
  device.destroy();
  if (error) throw new Error(error.message);
  const { vendor, architecture, device: model, description } = adapter.info;
  return { adapter: { vendor, architecture, model, description, webglRenderer }, results, timing };
}
