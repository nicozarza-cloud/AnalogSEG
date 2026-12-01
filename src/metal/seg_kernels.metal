// AnalogSEG — Metal compute kernels. Compiled at runtime from a source string that
// concatenates seg_params.h, seg_math.h, temporal_math.h, seg_metal_args.h and this file
// (cmake/EmbedMetal.cmake). Mirrors src/cuda/*.cu.

#define SEG_STORE(o, c) { (o)[0] = (c).x; (o)[1] = (c).y; (o)[2] = (c).z; (o)[3] = (c).w; }

kernel void segKernel(constant SegParams& Pc [[buffer(0)]], device const float* A [[buffer(1)]],
                      device const float* B [[buffer(2)]], device const float* cust [[buffer(3)]],
                      device float* out [[buffer(4)]], constant SegMWin& w [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]])
{
    const int x = w.x0 + (int)gid.x;
    const int ym = w.y0 + (int)gid.y;
    if (x >= w.x1 || ym >= w.y1) return;
    const struct SegParams P = Pc;
    const int py = P.flipY ? (P.height - 1 - ym) : ym;
    const struct SegF4 c = seg_pixel(P, A, B, cust, x, py);
    device float* o = out + (long)ym * w.outStride + x * 4;
    SEG_STORE(o, c);
}

// Strided copy (frame in / out of the temporal cache).
kernel void segCopy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                    constant SegMFrame& f [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, y = (int)gid.y;
    if (x >= f.W * 4 || y >= f.H) return;
    dst[(long)y * f.outStride + x] = src[(long)y * f.srcStride + x];
}

kernel void segClear(device float* dst [[buffer(0)]], constant SegMFrame& f [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, y = (int)gid.y;
    if (x >= f.W * 4 || y >= f.H) return;
    dst[(long)y * f.outStride + x] = 0.0f;
}

// a = levels
kernel void segTimeDisplace(constant SegParams& Pc [[buffer(0)]], device const float* cust [[buffer(1)]],
                            constant SegEchoes& lv [[buffer(2)]], device float* out [[buffer(3)]],
                            constant SegMFrame& f [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, ym = (int)gid.y;
    if (x >= f.W || ym >= f.H) return;
    const int py = f.flipY ? f.H - 1 - ym : ym;
    const struct SegParams P = Pc;
    const struct SegEchoes e = lv;
    const struct SegF4 c = seg_td_pixel(P, cust, e, f.a, f.W, x, ym, py);
    device float* o = out + (long)ym * f.outStride + x * 4;
    SEG_STORE(o, c);
}

// a = shiftPx, b = env
kernel void segChromaDelay(device const float* cur [[buffer(0)]], device const float* dl [[buffer(1)]],
                           device float* out [[buffer(2)]], constant SegMFrame& f [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, ym = (int)gid.y;
    if (x >= f.W || ym >= f.H) return;
    const int py = f.flipY ? f.H - 1 - ym : ym;
    const struct SegF4 c = seg_chroma_delay_pixel(cur, dl, f.W, f.H, f.flipY, f.a, f.b, x, ym, py);
    device float* o = out + (long)ym * f.outStride + x * 4;
    SEG_STORE(o, c);
}

// a = k0, b = k1
kernel void segLumaTrail(device const float* cur [[buffer(0)]], constant SegEchoes& ec [[buffer(1)]],
                         device float* out [[buffer(2)]], constant SegMFrame& f [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, ym = (int)gid.y;
    if (x >= f.W || ym >= f.H) return;
    const struct SegEchoes e = ec;
    const struct SegF4 c = seg_luma_trail_pixel(cur, e, f.a, f.b, f.W, x, ym);
    device float* o = out + (long)ym * f.outStride + x * 4;
    SEG_STORE(o, c);
}

// a..e = fbZoom, fbRotate, fbOffX, fbOffY, fbHue
kernel void segTrail(device const float* cur [[buffer(0)]], constant SegEchoes& ec [[buffer(1)]],
                     device float* out [[buffer(2)]], constant SegMFrame& f [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]])
{
    const int x = (int)gid.x, ym = (int)gid.y;
    if (x >= f.W || ym >= f.H) return;
    const int py = f.flipY ? f.H - 1 - ym : ym;
    const struct SegEchoes e = ec;
    const struct SegF4 c = seg_trail_pixel(cur, e, f.feedback, f.blend, f.a, f.b, f.c, f.d, f.e, f.W, f.H, f.flipY,
                                           x, ym, py);
    device float* o = out + (long)ym * f.outStride + x * 4;
    SEG_STORE(o, c);
}
