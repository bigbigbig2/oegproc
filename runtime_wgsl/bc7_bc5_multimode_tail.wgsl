let sub_blk = (lid3.y >> 2u) * 2u + (lid3.x >> 2u);
  let lane = (lid3.y & 3u) * 4u + (lid3.x & 3u);
  let b_slot = (sub_blk * 16u + lane) * 9u;
  wg_blk_tex[b_slot + 0u] = bc_r;
  wg_blk_tex[b_slot + 1u] = bc_g;
  wg_blk_tex[b_slot + 2u] = bc_b;
  wg_blk_tex[b_slot + 3u] = nx_01;
  wg_blk_tex[b_slot + 4u] = ny_01;
  wg_blk_tex[b_slot + 5u] = ao_01;
  wg_blk_tex[b_slot + 6u] = rgh_01;
  wg_blk_tex[b_slot + 7u] = met_01;
  wg_blk_tex[b_slot + 8u] = aux_01;
  workgroupBarrier();

  if (lid < 12u) {
    let sub_id = lid & 3u;
    let plane = lid >> 2u;
    let start = sub_id * 16u * 9u;
    let bx = wid.x * 2u + (sub_id & 1u);
    let by = wid.y * 2u + (sub_id >> 1u);
    let dst = wid.z * 3888u + plane * 1296u + by * 36u + bx;
    if (plane == 1u) {
      bc_out[dst] = fit_normal(start);
    } else {
      bc_out[dst] = fit_bc7_multimode(start, plane).words;
    }
  }
}

// P0-1C diagnostic tail. Codes and loss use the same UNORM8 grid as P0-1B.
fn xy_codes(pos: u32) -> vec2<f32> {
  return round(255.0 * vec2<f32>(wg_blk_tex[pos+3u], wg_blk_tex[pos+4u]));
}

const exact_indices = true;

fn nearest_step(delta: vec2<f32>, width: vec2<f32>) -> vec2<u32> {
  if (!exact_indices) {
    return vec2<u32>(round(clamp(delta/width*7.0,vec2<f32>(0),vec2<f32>(7))));
  }
  let num = vec2<u32>(clamp(delta,vec2<f32>(0),width))*7u;
  let den = vec2<u32>(width);
  let q = num/den;
  let twice = 2u*(num-q*den);
  let odd = (q & vec2<u32>(1)) == vec2<u32>(1);
  return q+select(vec2<u32>(0),vec2<u32>(1),(twice>den) | ((twice==den) & odd));
}

fn fit_normal(start: u32) -> vec4<u32> {
  var lo = vec2<f32>(255.0);
  var hi = vec2<f32>(0.0);
  for (var i=0u; i<16u; i++) {
    let xy = xy_codes(start + i*9u);
    lo = min(lo, xy);
    hi = max(hi, xy);
  }
  let span = hi-lo;
  let sum = lo+hi;
  let first = clamp(floor((sum-7.0+select(vec2<f32>(0),vec2<f32>(1),sum<vec2<f32>(255)))*0.5),
                    vec2<f32>(0), vec2<f32>(248));
  let safe = max(span, vec2<f32>(1));
  var gain = vec2<f32>(0);
  for (var i=0u; i<16u; i++) {
    let pos = start + i*9u;
    let xy = xy_codes(pos);
    let n = xy/127.5-1.0;
    let r = max(0.035, round(wg_blk_tex[pos+6u]*255.0)/255.0);
    let distance = (xy-lo)*7.0;
    let rem = distance-floor(distance/safe)*safe;
    let err = min(rem, span-rem);
    let off = xy-first;
    let clip = (off-clamp(off,vec2<f32>(0),vec2<f32>(7)))*7.0;
    gain += (err*err-clip*clip)/(dot(n,n)+r*r*r*r);
  }
  let unit = (span>vec2<f32>(1)) & (span<=vec2<f32>(9)) & (gain>vec2<f32>(0));
  hi = select(hi, first+7.0, unit);
  lo = select(lo, first, unit);
  var low = vec2<u32>(hi) | (vec2<u32>(lo)<<vec2<u32>(8u));
  var high = vec2<u32>(0);
  let codes = array<u32,8>(0,2,3,4,5,6,7,1);
  for (var i=0u; i<16u; i++) {
    let xy = xy_codes(start+i*9u);
    let step = nearest_step(hi-xy,max(hi-lo,vec2<f32>(1)));
    let index = vec2<u32>(codes[step.x],codes[step.y]);
    let bit = 16u+3u*i;
    if (bit<32u) {
      low |= index<<vec2<u32>(bit);
      if (bit>29u) { high |= index>>vec2<u32>(32u-bit); }
    } else {
      high |= index<<vec2<u32>(bit-32u);
    }
  }
  return vec4<u32>(low.x, high.x, low.y, high.y);
}

fn read_pixel(pos: u32, plane: u32) -> vec4<u32> {
  if (plane == 0u) {
    return vec4<u32>(round(vec4<f32>(wg_blk_tex[pos],wg_blk_tex[pos+1u],
        wg_blk_tex[pos+2u],wg_blk_tex[pos+8u])*255.0));
  }
  return vec4<u32>(round(vec4<f32>(wg_blk_tex[pos+5u],wg_blk_tex[pos+6u],
      wg_blk_tex[pos+7u],1.0)*255.0));
}

const normalized_cost = false;

struct Fit {
  words: vec4<u32>,
  error: vec4<u32>,
}

fn fit_separate(start: u32, plane: u32, rotation: u32, a: vec4<u32>, b: vec4<u32>, mode4: bool) -> Fit {
  let shift = select(1u, 3u, mode4);
  var qa = a.xyz >> vec3<u32>(shift);
  var qb = b.xyz >> vec3<u32>(shift);
  var sa = a.w >> select(0u,2u,mode4);
  var sb = b.w >> select(0u,2u,mode4);
  let extend = vec3<u32>(8u-2u*shift);
  let pa = (qa << vec3<u32>(shift)) | (qa >> extend);
  let pb = (qb << vec3<u32>(shift)) | (qb >> extend);
  let la = select(sa,(sa<<2u)|(sa>>4u),mode4);
  let lb = select(sb,(sb<<2u)|(sb>>4u),mode4);
  let axis = vec3<f32>(pb)-vec3<f32>(pa);
  let proj = axis*(3.0/max(dot(axis,axis),1.0));
  let scale = select(3u,7u,mode4);
  let inv = f32(scale)/max(1.0,f32(lb)-f32(la));
  let w2 = array<u32,4>(0,21,43,64);
  let w3 = array<u32,8>(0,9,18,27,37,46,55,64);
  var rgb_bits = 0u;
  var scalar_lo = 0u;
  var scalar_hi = 0u;
  var flip_rgb = false;
  var flip_scalar = false;
  var cost = vec4<u32>(0);
  for (var i=0u; i<16u; i++) {
    let raw = read_pixel(start+i*9u, plane);
    var p = raw;
    if (rotation==3u) { p=raw.xywz; }
    if (rotation==2u) { p=raw.xwzy; }
    let ci = u32(round(clamp(dot(vec3<f32>(p.xyz)-vec3<f32>(pa),proj),0.0,3.0)));
    let si = u32(round(clamp((f32(p.w)-f32(la))*inv,0.0,f32(scale))));
    let cr = (pa*(64u-w2[ci])+pb*w2[ci]+vec3<u32>(32u))>>vec3<u32>(6u);
    let weight = select(w2[si & 3u], w3[si], mode4);
    let sr = (la*(64u-weight)+lb*weight+32u)>>6u;
    let diff = vec4<i32>(p)-vec4<i32>(vec4<u32>(cr,sr));
    cost += vec4<u32>(diff*diff);
    if (i==0u) {
      flip_rgb = ci>=2u;
      flip_scalar = si>scale/2u;
    }
    let c = select(ci,3u-ci,flip_rgb);
    let s = select(si,scale-si,flip_scalar);
    rgb_bits |= c << (max(1u,2u*i)-1u);
    let bit = max(1u,select(2u,3u,mode4)*i)-1u;
    if (bit<32u) {
      scalar_lo |= s<<bit;
      if (bit>29u) { scalar_hi |= s>>(32u-bit); }
    } else { scalar_hi |= s<<(bit-32u); }
  }
  if (flip_rgb) { let tmp=qa; qa=qb; qb=tmp; }
  if (flip_scalar) { let tmp=sa; sa=sb; sb=tmp; }
  var words: vec4<u32>;
  if (mode4) {
    // Mode 4. Header 8, RGB endpoints 30, alpha 12, indices 31+47.
    words.x = 16u | (rotation<<5u) | (qa.x<<8u) | (qb.x<<13u) | (qa.y<<18u) | (qb.y<<23u) | (qa.z<<28u);
    words.y = (qa.z>>4u) | (qb.z<<1u) | (sa<<6u) | (sb<<12u) | (rgb_bits<<18u);
    words.z = (rgb_bits>>14u) | (scalar_lo<<17u);
    words.w = (scalar_lo>>15u) | (scalar_hi<<17u);
  } else {
    // Mode 5. Header 8, RGB endpoints 42, alpha 16, indices 31+31.
    words.x = 32u | (rotation<<6u) | (qa.x<<8u) | (qb.x<<15u) | (qa.y<<22u) | (qb.y<<29u);
    words.y = (qb.y>>3u) | (qa.z<<4u) | (qb.z<<11u) | (sa<<18u) | (sb<<26u);
    words.z = (sb>>6u) | (rgb_bits<<2u);
    words.w = (rgb_bits>>30u) | (scalar_lo<<1u);
  }
  return Fit(words,cost);
}


// P0-2H. The two RGB indices at the ends of the range have weights 0 and 64.
// The first pixel has a one-bit anchor. The other indices use two bits each.
fn rgb_weight(stream: u32, i: u32) -> i32 {
  let index = (stream >> (max(2u*i,1u)-1u)) & select(3u,1u,i==0u);
  return array<i32,4>(0,21,43,64)[index];
}

fn rgb_extend(q: vec3<i32>, shift: u32) -> vec3<i32> {
  return (q << vec3<u32>(shift)) | (q >> vec3<u32>(8u-2u*shift));
}

fn nearest_rgb(num: vec3<i32>, det: i32, shift: u32) -> vec3<i32> {
  var low = vec3<i32>(0);
  // Adjacent expanded codes determine the exact midpoint. Ties go to the smaller code.
  for (var bit=8u-shift; bit>0u; bit--) {
    let high = low + vec3<i32>(1i << (bit-1u));
    let twice_mid = rgb_extend(high-vec3<i32>(1),shift)+rgb_extend(high,shift);
    low = select(low, high, 2*num > det*twice_mid);
  }
  return low;
}

fn refit_color(start: u32, fit: Fit) -> Fit {
  var words = fit.words;
  let four = (words.x & 31u)==16u;
  let shift = select(1u,3u,four);
  let stream = select((words.z>>2u)|(words.w<<30u),(words.y>>18u)|(words.z<<14u),four);
  var s = 0i;
  var t = 0i;
  var u = vec3<i32>(0);
  var v = vec3<i32>(0);
  for (var i=0u; i<16u; i++) {
    let w = rgb_weight(stream,i);
    let color = vec3<i32>(read_pixel(start+i*9u,0u).xyz);
    s += w;
    t += w*w;
    u += color;
    v += w*color;
  }
  let det = 16*t-s*s;
  if (det==0) { return fit; }
  // Each product in the two numerators is bounded by 65536*4080.
  let a = t*u-s*v;
  let b = a+64*(16*v-s*u);
  let qa = nearest_rgb(a,det,shift);
  let qb = nearest_rgb(b,det,shift);
  let pa = rgb_extend(qa,shift);
  let pb = rgb_extend(qb,shift);
  var cost = vec3<i32>(0);
  for (var i=0u; i<16u; i++) {
    let w = rgb_weight(stream,i);
    let rgb = ((64-w)*pa + w*pb + vec3<i32>(32)) >> vec3<u32>(6u);
    let delta = rgb-vec3<i32>(read_pixel(start+i*9u,0u).xyz);
    cost += delta*delta;
  }
  let bits = 8u-shift;
  let pair = vec3<u32>(qa) | (vec3<u32>(qb) << vec3<u32>(bits));
  let mask = select(vec3<u32>(0),vec3<u32>((1u<<(2u*bits))-1u),vec3<u32>(cost)<fit.error.xyz);
  // RGB fields begin at bit 8. The third pair straddles the two words in Mode 4.
  if (four) {
    words.x = (words.x & ~((mask.x<<8u)|(mask.y<<18u)|(mask.z<<28u)))
            | (((pair.x&mask.x)<<8u)|((pair.y&mask.y)<<18u)|((pair.z&mask.z)<<28u));
    words.y = (words.y & ~(mask.z>>4u)) | ((pair.z&mask.z)>>4u);
  } else {
    words.x = (words.x & ~((mask.x<<8u)|(mask.y<<22u)))
            | (((pair.x&mask.x)<<8u)|((pair.y&mask.y)<<22u));
    words.y = (words.y & ~((mask.y>>10u)|(mask.z<<4u)))
            | (((pair.y&mask.y)>>10u)|((pair.z&mask.z)<<4u));
  }
  return Fit(words,vec4<u32>(min(vec3<u32>(cost),fit.error.xyz),fit.error.w));
}
// P1-2 independent BC7 Mode 4/5/6 candidate additions.
// The base tail supplies Fit, read_pixel and fit_separate.

// Both endpoints have their own parity, shared by all four components.
fn shared_endpoint(value: vec4<f32>) -> vec4<u32> {
  let even = 2.0*clamp(round(value*0.5),vec4<f32>(0),vec4<f32>(127));
  let odd = 2.0*clamp(round((value-1.0)*0.5),vec4<f32>(0),vec4<f32>(127))+1.0;
  return vec4<u32>(select(even,odd,dot(odd-value,odd-value)<dot(even-value,even-value)));
}

fn fit_mode6(start: u32, plane: u32) -> Fit {
  var mean_v = vec3<f32>(0.0);
  for (var ti=0u; ti<16u; ti++) {
    let p = read_pixel(start + ti*9u, plane);
    mean_v += vec3<f32>(p.xyz);
  }
  mean_v *= 0.0625;

  let seed = select(vec3<f32>(0.57735, 0.57735, 0.57735),
                    vec3<f32>(0.40825, -0.70711, 0.57735), plane==2u);
  var cov_v = vec3<f32>(0.0);
  for (var ti=0u; ti<16u; ti++) {
    let p = read_pixel(start + ti*9u, plane);
    let d = vec3<f32>(p.xyz) - mean_v;
    cov_v += d * dot(d, seed);
  }
  let cv2 = dot(cov_v, cov_v);
  let axis = select(seed, cov_v * inverseSqrt(max(cv2, 1e-10)), cv2 > 1e-10);
  var t_min = 1e9;
  var t_max = -1e9;
  for (var ti=0u; ti<16u; ti++) {
    let p = read_pixel(start + ti*9u, plane);
    let t = dot(vec3<f32>(p.xyz) - mean_v, axis);
    t_min = min(t_min, t);
    t_max = max(t_max, t);
  }

  let inv_span = 15.0 / max(t_max - t_min, 1e-5);
  let weights = array<u32,16>(0u,4u,9u,13u,17u,21u,26u,30u,
                              34u,39u,43u,47u,51u,55u,60u,64u);
  var idx_lo = 0u;
  var idx_hi = 0u;
  var flip = false;
  var sum_w = 0i;
  var sum_ww = 0i;
  var sum_c = vec4<i32>(0);
  var sum_wc = vec4<i32>(0);
  for (var i=0u; i<16u; i++) {
    let p = read_pixel(start + i*9u, plane);
    let tv = dot(vec3<f32>(p.xyz) - mean_v, axis);
    let index = u32(clamp(round((tv-t_min)*inv_span), 0.0, 15.0));
    if (i==0u) { flip = index>=8u; }
    let iv = select(index, 15u-index, flip);
    if (i < 8u) {
      idx_lo |= iv << max(1u,4u*i);
    } else {
      idx_hi |= iv << (4u*i-32u);
    }
    let w = i32(weights[iv]);
    sum_w += w;
    sum_ww += w*w;
    sum_c += vec4<i32>(p);
    sum_wc += w*vec4<i32>(p);
  }
  // Fixed-index least squares. det <= 16^2 * 64^2 / 4.
  let det = 16*sum_ww-sum_w*sum_w;
  let a = sum_ww*sum_c-sum_w*sum_wc;
  let b = a+64*(16*sum_wc-sum_w*sum_c);
  if (det==0) { return Fit(vec4<u32>(0u),vec4<u32>(1040401u)); }
  let q0 = shared_endpoint(vec4<f32>(a)/f32(det));
  let q1 = shared_endpoint(vec4<f32>(b)/f32(det));
  idx_lo |= q1.x & 1u;
  var cost = vec4<u32>(0);
  for (var i=0u; i<16u; i++) {
    let word = select(idx_lo,idx_hi,i>=8u);
    let index = (word >> max(select(0u,1u,i==0u),4u*(i&7u))) & select(15u,7u,i==0u);
    let w = weights[index];
    let decoded = ((64u-w)*q0 + w*q1 + vec4<u32>(32u)) >> vec4<u32>(6u);
    let p = read_pixel(start+i*9u,plane);
    // Exclude any candidate that would create a nonzero dielectric texel.
    if (plane==2u && p.z==0u && decoded.z!=0u) {
      return Fit(vec4<u32>(0u),vec4<u32>(1040401u));
    }
    let d = vec4<i32>(p) - vec4<i32>(decoded);
    cost += vec4<u32>(d*d);
  }

  // Mode 6 endpoint fields have two shared endpoint p-bits. This packing is
  // the same standard 128-bit layout consumed by WebGPU bc7-rgba-unorm.
  let w0 = 0x40u | ((q0.x >> 1u) << 7u) | ((q1.x >> 1u) << 14u)
         | ((q0.y >> 1u) << 21u) | (((q1.y >> 1u) & 0xFu) << 28u);
  let w1 = ((q1.y >> 5u) & 0x7u) | ((q0.z >> 1u) << 3u)
         | ((q1.z >> 1u) << 10u) | ((q0.w>>1u) << 17u) | ((q1.w>>1u) << 24u)
         | ((q0.x & 1u) << 31u);
  return Fit(vec4<u32>(w0,w1,idx_lo,idx_hi), cost);
}

fn fit_bc7_multimode(start: u32, plane: u32) -> Fit {
  var squared = vec4<u32>(0);
  var total = vec4<u32>(0);
  var lo = vec4<u32>(255u);
  var hi = vec4<u32>(0u);
  for (var i=0u; i<16u; i++) {
    let p = read_pixel(start+i*9u, plane);
    squared += p*p;
    total += p;
    lo = min(lo,p);
    hi = max(hi,p);
  }

  var rotation = 0u;
  if (plane==2u) {
    if (lo.z==hi.z) {
      rotation=2u;
      lo=lo.xwzy;
      hi=hi.xwzy;
    } else {
      rotation=3u;
      lo=lo.xywz;
      hi=hi.xywz;
    }
  }
  let span = hi.xyz-lo.xyz;
  let axis = select(select(0u,1u,span.y>span.x),2u,span.z>max(span.x,span.y));
  var a = lo;
  var b = hi;
  for (var i=0u; i<16u; i++) {
    let raw = read_pixel(start+i*9u, plane);
    var p = raw;
    if (rotation==3u) { p=raw.xywz; }
    if (rotation==2u) { p=raw.xwzy; }
    if (p[axis]==lo[axis]) { a=vec4<u32>(p.xyz,lo.w); }
    if (p[axis]==hi[axis]) { b=vec4<u32>(p.xyz,hi.w); }
  }

  let four = fit_separate(start, plane, rotation, a, b, true);
  let five = fit_separate(start, plane, rotation, a, b, false);
  var best = five;
  if (plane==0u) {
    let variance = vec4<f32>(16u*squared-total*total)/256.0;
    let w = 1.0/max(variance,vec4<f32>(64,64,64,16)/12.0);
    if (dot(vec4<f32>(four.error),w)<dot(vec4<f32>(five.error),w)) { best=four; }
    best = refit_color(start,best);
  } else {
    if (dot(vec4<f32>(four.error),vec4<f32>(1)) < dot(vec4<f32>(five.error),vec4<f32>(1))) {
      best = four;
    }
    if (rotation==2u) { best.error = best.error.xwzy; }
    if (rotation==3u) { best.error = best.error.xywz; }
  }
  // Preserve every channel's SSE against the separate-index solution.
  let six = fit_mode6(start,plane);
  if (plane==2u && all(six.error.xyz<=best.error.xyz) && any(six.error.xyz<best.error.xyz)) { return six; }
  if (all(six.error<=best.error) && any(six.error<best.error)) { return six; }
  return best;
}
