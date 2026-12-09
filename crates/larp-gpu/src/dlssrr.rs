//! NVIDIA DLSS Ray Reconstruction guide capture and GPU unpack.
//! The title's original reflection denoiser remains in the render graph.
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::{HostList, transition};
use crate::object::This;

const DEFAULT_PRESET: u32 = 6;


static REQUESTED: AtomicBool = AtomicBool::new(false);
static PRESET: AtomicU32 = AtomicU32::new(DEFAULT_PRESET);
static HIT_DISTANCE: AtomicBool = AtomicBool::new(true);
static READY: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_HIT: AtomicBool = AtomicBool::new(false);

// The settings layer owns environment overrides and sends effective values here.
const FILTER_GUIDES: u32 = 1 << 5;
const ENV_BRDF: u32 = 1 << 6;
const FILL_HIT: u32 = 1 << 7;
const SPEC_MV: u32 = 1 << 8;
static GUIDE_OPTIONS: AtomicU32 = AtomicU32::new(ENV_BRDF);

fn set_guide(bit: u32, enabled: bool) {
    if enabled { GUIDE_OPTIONS.fetch_or(bit, Relaxed); } else { GUIDE_OPTIONS.fetch_and(!bit, Relaxed); }
}

pub fn ask_env_brdf(on: bool) { set_guide(ENV_BRDF, on); }
pub fn ask_guide_filter(on: bool) { set_guide(FILTER_GUIDES, on); }
pub fn ask_hit_fill(on: bool) { set_guide(FILL_HIT, on); }
pub fn ask_spec_mv(on: bool) { set_guide(SPEC_MV, on); }
pub(crate) fn guide_options() -> u32 { GUIDE_OPTIONS.load(Relaxed) }

pub fn ask(on: bool) {
    REQUESTED.store(on, Relaxed);
    if !on { note_eval(false, false); }
}

pub fn ask_preset(value: u32) {
    PRESET.store(if (1..=6).contains(&value) { value } else { DEFAULT_PRESET }, Relaxed);
}

pub fn ask_hit_distance(on: bool) {
    HIT_DISTANCE.store(on, Relaxed);
}

pub(crate) fn wanted() -> bool {
    REQUESTED.load(Relaxed)
}

pub(crate) fn ready() -> bool {
    READY.load(Relaxed)
}

pub(crate) fn hit_distance_wanted() -> bool {
    wanted() && ready() && HIT_DISTANCE.load(Relaxed)
}

pub(crate) fn preset() -> u32 {
    PRESET.load(Relaxed)
}

pub(crate) fn preset_name() -> char {
    char::from(b'A' + (preset() - 1) as u8)
}

pub(crate) fn note_ready(available: bool) {
    READY.store(available, Relaxed);
    if !available { note_eval(false, false); }
}

pub(crate) fn note_eval(active: bool, has_hit: bool) {
    let previous = ACTIVE.swap(active, Relaxed);
    LAST_HIT.store(active && has_hit, Relaxed);
    if active && !previous {
        static FIRST: AtomicBool = AtomicBool::new(false);
        if !FIRST.swap(true, Relaxed) {
            tracing::info!(preset = %preset_name(), has_hit, "DLSS-RR: first successful evaluation");
        }
    }
}

pub fn active() -> bool {
    ACTIVE.load(Relaxed)
}

pub fn status() -> String {
    if wanted() && crate::dlss::upscaler() != crate::dlss::DLSS {
        "光线重建需要启用 DLSS 超分".to_owned()
    } else if active() {
        let hit = if LAST_HIT.load(Relaxed) { "已接入反射命中距离" } else if hit_distance_wanted() { "等待反射命中距离" } else { "反射命中距离已关闭" };
        format!("光线重建运行中 · 预设 {} · {hit}", preset_name())
    } else if ready() {
        format!("光线重建已就绪 · 预设 {} · 等待匹配的画面数据", preset_name())
    } else if wanted() {
        "光线重建不可用 · 使用普通 DLSS".to_owned()
    } else {
        "光线重建已关闭".to_owned()
    }
}
#[derive(Clone, Copy)]
struct GbufEntry {
    vectors: usize,
    depth: usize,
    rt0: usize,
    rt1: usize,
    rt2: usize,
}

static GBUF_RING: Mutex<Vec<GbufEntry>> = Mutex::new(Vec::new());

/// Records a 6-MRT + depth G-buffer bind from `draw.rs::set_targets`.
pub(crate) fn note_mrt(targets: &[usize], depth: usize) {
    if targets.len() != 6 || depth == 0 {
        return;
    }
    let (rt0, rt1, rt2, vectors) = (targets[0], targets[1], targets[2], targets[4]);
    if rt0 == 0 || rt1 == 0 || rt2 == 0 || vectors == 0 {
        return;
    }
    let entry = GbufEntry { vectors, depth, rt0, rt1, rt2 };
    let mut ring = GBUF_RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = ring.iter_mut().find(|e| e.vectors == vectors && e.depth == depth) {
        *existing = entry;
    } else {
        if ring.len() >= 8 {
            ring.remove(0);
        }
        ring.push(entry);
    }
}

fn lookup_gbuffer(vectors: This, depth: This) -> Option<[This; 3]> {
    let (v, d) = (vectors as usize, depth as usize);
    let ring = GBUF_RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.iter()
        .rev()
        .find(|e| e.vectors == v && e.depth == d)
        .map(|e| [e.rt0 as This, e.rt1 as This, e.rt2 as This])
}

struct HitSnap(ID3D12Resource);

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HitSnap {}
unsafe impl Sync for HitSnap {}

// The hit-distance snapshot path is kept for a follow-up; the 6-MRT guide
// path in this change does not wire it to the title's resolve yet.
#[allow(dead_code)]
#[derive(Default)]
struct HitSnapPool {
    half_size: [u32; 2],
    textures: Vec<Arc<HitSnap>>,
}

struct HitEntry {
    vectors: usize,
    depth: usize,
    frame: u64,
    snap: Arc<HitSnap>,
}

#[allow(dead_code)]
static HIT_POOL: Mutex<HitSnapPool> = Mutex::new(HitSnapPool { half_size: [0, 0], textures: Vec::new() });
static HIT_RING: Mutex<Vec<HitEntry>> = Mutex::new(Vec::new());
fn make_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    uav: bool,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed texture creation.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST_STATE, None, &mut made)?;
    }
    let tex = made.ok_or_else(windows::core::Error::empty)?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &tex);
    Ok(tex)
}

#[allow(dead_code)]
fn hit_snap_texture(device: &ID3D12Device, half_size: [u32; 2]) -> Option<Arc<HitSnap>> {
    let mut pool = HIT_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.half_size != half_size {
        pool.half_size = half_size;
        pool.textures.clear();
    }
    if let Some(snap) = pool.textures.iter().find(|snap| Arc::strong_count(snap) == 1) {
        return Some(snap.clone());
    }
    if pool.textures.len() == 4 {
        return None;
    }
    let texture = make_texture(device, half_size, DXGI_FORMAT_R16G16B16A16_FLOAT, false).ok()?;
    let snap = Arc::new(HitSnap(texture));
    pool.textures.push(snap.clone());
    Some(snap)
}
/// Snapshots the top-left `(W/2) x (H/2)` specular ray hit-distance subrect of
/// `hit_src` (`Srv s1+16` of `71883e40620a567a`) before the title aliases it.
/// Uses `CopyTextureRegion` + enhanced barriers on `hit_src` so the currently
/// bound compute pipeline, root signature, and descriptor heaps stay intact.
#[allow(dead_code)]
pub(crate) fn snapshot_hit_distance(list: &HostList, vectors: usize, depth: usize, hit_src: usize) {
    if !hit_distance_wanted() || vectors == 0 || depth == 0 || hit_src == 0 {
        return;
    }
    let Some(texture) = crate::resource::host_resource(hit_src as This) else { return };
    let Some(host_texture) = crate::resource::host_copy(hit_src as This) else { return };
    let Some(layout) = list.layout_now(&host_texture) else { return };
    // SAFETY: a live D3D12 texture resource.
    let desc = unsafe { texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || desc.DepthOrArraySize != 1
        || desc.MipLevels != 1
        || desc.SampleDesc.Count != 1
        || desc.Width < 2
        || desc.Height < 2
    {
        return;
    }
    let half_size = [(desc.Width as u32).div_ceil(2), desc.Height.div_ceil(2)];
    let Some(host) = crate::host::host() else { return };
    let Some(snap) = hit_snap_texture(&host.device, half_size) else { return };

    let [to, back] = crate::barriers::around(
        texture,
        crate::barriers::WHOLE,
        layout,
        crate::barriers::ACCESS_COPY_SOURCE,
    );
    let src_box = D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: half_size[0],
        bottom: half_size[1],
        back: 1,
    };
    // SAFETY: `snap` and `texture` are live for the duration of this scope and kept
    // alive on `list` below; `transmute_copy` populates `ManuallyDrop` without extra Drop.
    unsafe {
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&snap.0),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.list.ResourceBarrier(&[transition(&snap.0, REST_STATE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
        list.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, Some(&src_box));
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
        list.list.ResourceBarrier(&[transition(&snap.0, D3D12_RESOURCE_STATE_COPY_DEST, REST_STATE)]);
    }
    list.hold(Box::new(snap.clone()));
    list.hold(Box::new(host_texture));

    let mut ring = HIT_RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = ring.iter_mut().find(|e| e.vectors == vectors && e.depth == depth) {
        existing.snap = snap;
        existing.frame = crate::frame::current();
    } else {
        if ring.len() >= 8 {
            ring.remove(0);
        }
        ring.push(HitEntry { vectors, depth, snap, frame: crate::frame::current() });
    }

    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            half_size = format_args!("{}x{}", half_size[0], half_size[1]),
            "DLSS-RR: captured first RT reflection SpecularHitDistance snapshot"
        );
    }
}

fn take_hit_snap(vectors: This, depth: This) -> Option<Arc<HitSnap>> {
    if !hit_distance_wanted() {
        return None;
    }
    let (v, d) = (vectors as usize, depth as usize);
    let mut ring = HIT_RING.lock().unwrap_or_else(|e| e.into_inner());
    let pos = ring.iter().rposition(|e| e.vectors == v && e.depth == d)?;
    let entry = ring.remove(pos);
    (entry.frame == crate::frame::current()).then_some(entry.snap)
}

/// Resting state of our unpacked textures between dispatches (ready for NGX to read).
const REST_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// Each in-flight dispatch owns a slice until its host list releases it.
const VIEWS_PER_PASS: u32 = 11;
const RING_SLOTS: u32 = 4;
const TOTAL_VIEWS: u32 = VIEWS_PER_PASS * RING_SLOTS;

/// Depth/stencil-only typed resources cannot be reinterpreted as SRVs. The host
/// uses typeless family resources for depth that the title also samples.
fn depth_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => {
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        }
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => {
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        }
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn depth_guides_only_reinterpret_typeless_or_matching_srv_formats() {
    for fmt in [DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8G8B8A8_UNORM] {
        assert_eq!(depth_srv_format(fmt), None);
    }
    assert_eq!(depth_srv_format(DXGI_FORMAT_R32_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT));
    assert_eq!(depth_srv_format(DXGI_FORMAT_R32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
    assert_eq!(depth_srv_format(DXGI_FORMAT_R24G8_TYPELESS), Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS));
}

fn mv_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt {
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => Some(DXGI_FORMAT_R16G16_FLOAT),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => Some(DXGI_FORMAT_R32G32_FLOAT),
        _ => None,
    }
}

const UNPACK_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint Width;
    uint Height;
    // bit 0: HasHit, bit 1: HasSpecMv, bit 2: HasCamera, bit 3: DepthInverted,
    // bit 4: HasDepth, bit 5: GuideFilter, bit 6: UseEnvBrdf, bit 7: FillHit
    uint Flags;
    float _pad0;
    float2 MvScale;
    float2 InvMvScale;
    float NearP;
    float FarP;
    float InvSx;     // 1.0 / to_clip[0][0]
    float InvSy;     // 1.0 / to_clip[1][1]
    float3 CamRight; // world-space camera +X axis (row 0 of to_world)
    float _pad1;
    float3 CamUp;    // world-space camera +Y axis (row 1 of to_world)
    float _pad2;
    float3 CamBack;  // world-space camera +Z axis (row 2 of to_world, pointing behind eye)
    float _pad3;
    float4 PrevM0;   // rows 0..3 of current-camera-relative -> previous unjittered clip
    float4 PrevM1;
    float4 PrevM2;
    float4 PrevM3;
};

Texture2D<float4> gRT0           : register(t0);
Texture2D<float4> gRT1           : register(t1);
Texture2D<float4> gRT2           : register(t2);
Texture2D<float4> gHitSnap       : register(t3);
Texture2D<float>  gDepth         : register(t4);
Texture2D<float2> gMotionVectors : register(t5);

RWTexture2D<float4> gDiffuseAlbedo       : register(u0);
RWTexture2D<float4> gSpecularAlbedo      : register(u1);
RWTexture2D<float4> gNormalRoughness     : register(u2);
RWTexture2D<float>  gSpecularHitDistance : register(u3);
RWTexture2D<float2> gSpecularMvec        : register(u4);

float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow(max((c + 0.055f) / 1.055f, 0.0f), 2.4f);
}

// 24-bit 12:12 Signed Octahedral World-Space Normal (RT1.yzw).
float3 decode_oct24(float4 rt1) {
    uint b0 = (uint)(rt1.y * 255.0f + 0.5f);
    uint b1 = (uint)(rt1.z * 255.0f + 0.5f);
    uint b2 = (uint)(rt1.w * 255.0f + 0.5f);
    uint packed24 = b0 | (b1 << 8u) | (b2 << 16u);
    float qx = (float)(packed24 & 0xfffu) * (2.0f / 4095.0f) - 1.0f;
    float qy = (float)((packed24 >> 12u) & 0xfffu) * (2.0f / 4095.0f) - 1.0f;
    float qz = (1.0f - abs(qx)) - abs(qy);
    float qt = saturate(-qz);
    qx += (qx >= 0.0f) ? -qt : qt;
    qy += (qy >= 0.0f) ? -qt : qt;
    float3 n = float3(qx, qy, qz);
    float len2 = dot(n, n);
    return (len2 > 1e-8f) ? (n * rsqrt(len2)) : float3(0.0f, 0.0f, 1.0f);
}

// Lazarov / Karis / NVIDIA DLSS-RR pre-integrated EnvBRDF specular albedo,
// with the title's own F90 specular micro-occlusion (saturate(16.5 * sum(f0)))
// so low-F0 matte/crevice surfaces do not receive bright grazing Fresnel spikes.
float3 env_brdf_approx(float3 f0, float roughness, float ndotv) {
    float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    float4 c1 = float4( 1.0f,  0.0425f,  1.04f, -0.04f);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * ndotv)) * r.x + r.y;
    float2 ab = float2(-1.04f, 1.04f) * a004 + r.zw;
    float micro_occ = saturate(16.5f * (f0.x + f0.y + f0.z));
    return saturate(f0 * ab.x + ab.y * micro_occ);
}

// Zero is the invalid/far background sentinel for both depth conventions.
float linear_depth(float hw_depth) {
    float rz = ((Flags & 8u) != 0u) ? hw_depth : (1.0f - hw_depth);
    float z = 0.0f;
    if (isfinite(rz) && rz > 1e-6f && rz <= 1.0f) {
        z = (NearP * FarP) / (NearP + rz * (FarP - NearP));
    }
    return z;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= Width || dtid.y >= Height) {
        return;
    }
    int3 p = int3(dtid.xy, 0);
    float4 rt0 = gRT0.Load(p);
    float4 rt1 = gRT1.Load(p);
    float4 rt2 = gRT2.Load(p);

    // Diffuse albedo (sRGB -> linear). Title already bakes (1 - metallic) into RT0.
    float3 diffuse = float3(
        srgb_to_linear(rt0.x),
        srgb_to_linear(rt0.y),
        srgb_to_linear(rt0.z)
    );

    // Specular F0 reflectance: inverse of o = sqrt(1 - sqrt(1 - F0)).
    float3 u = 1.0f - rt2.xyz * rt2.xyz;
    float3 f0 = saturate(1.0f - u * u);

    // Roughness = 1 - smoothness (RT1.x), and decoded oct24 world normal (RT1.yzw).
    float roughness = saturate(1.0f - rt1.x);
    float3 n = decode_oct24(rt1);

    float ndc_x = ((float(dtid.x) + 0.5f) / float(Width)) * 2.0f - 1.0f;
    float ndc_y = 1.0f - ((float(dtid.y) + 0.5f) / float(Height)) * 2.0f;
    float3 ray_unnorm = (ndc_x * InvSx) * CamRight + (ndc_y * InvSy) * CamUp - CamBack;
    float3 ray_dir = normalize(ray_unnorm);

    float z_lin = ((Flags & 16u) != 0u) ? linear_depth(gDepth.Load(p)) : 0.0f;
    bool valid_depth = z_lin > 0.0f;

    // Depth-aware 3x3 Toksvig normal & roughness stabilization for grazing-angle
    // surfaces (e.g. polished wood floors, wet asphalt edges) where 1080p normal/
    // roughness maps alias pixel-to-pixel under sub-pixel jitter and cause DLSS-RR
    // Preset F to preserve specular grain instead of denoising smoothly.
    // Smooth mirrors/car paint (n_len ~ 1) and depth/normal edges stay razor-sharp.
    float3 n_out = n;
    float r_out = roughness;
    if ((Flags & 32u) != 0u && valid_depth) {
        float z_eps = max(z_lin * 0.015f, 0.025f);
        float3 n_sum = n * 2.0f;
        float r_sum = roughness * 2.0f;
        float w_sum = 2.0f;
        int2 max_xy = int2(int(Width) - 1, int(Height) - 1);
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                int2 q = clamp(int2(dtid.xy) + int2(dx, dy), int2(0, 0), max_xy);
                float zq = linear_depth(gDepth.Load(int3(q, 0)));
                if (zq > 0.0f) {
                    float dz = abs(zq - z_lin);
                    if (dz < z_eps) {
                        float4 rt1q = gRT1.Load(int3(q, 0));
                        float3 nq = decode_oct24(rt1q);
                        float ndot = dot(n, nq);
                        if (ndot > 0.72f) {
                            float wz = 1.0f - (dz / z_eps);
                            float wn = saturate((ndot - 0.72f) / 0.28f);
                            float ws = (dx == 0 || dy == 0) ? 1.0f : 0.707f;
                            float w = wz * wn * ws;
                            n_sum += nq * w;
                            r_sum += saturate(1.0f - rt1q.x) * w;
                            w_sum += w;
                        }
                    }
                }
            }
        }
        float3 n_avg = n_sum / w_sum;
        float n_len = length(n_avg);
        float3 n_filt = (n_len > 1e-4f) ? (n_avg / n_len) : n;
        float r_filt = r_sum / w_sum;
        float toksvig = saturate((1.0f - n_len) / max(n_len, 0.25f));
        float r_toksvig = sqrt(saturate(r_filt * r_filt + toksvig * 0.65f));
        float ndotv_filt = saturate(dot(n_filt, -ray_dir));
        float grazing = saturate((0.75f - ndotv_filt) / 0.45f);
        float alias_w = saturate(toksvig * 12.0f);
        float filt_w = saturate(max(grazing * 0.85f, alias_w * 0.75f));
        n_out = normalize(lerp(n, n_filt, filt_w));
        r_out = lerp(roughness, r_toksvig, filt_w);
    }

    // View-dependent Fresnel EnvBRDF specular albedo for DLSS-RR using stabilized
    // normal/roughness and a soft grazing NdotV floor to prevent demodulation spikes.
    float3 spec = f0;
    if ((Flags & 64u) != 0u && (Flags & 4u) != 0u && max(f0.x, max(f0.y, f0.z)) > 1e-4f) {
        float ndotv = max(saturate(dot(n_out, -ray_dir)), 0.12f);
        spec = env_brdf_approx(f0, r_out, ndotv);
    }

    // Keep the title's finite center hit. Only a missing hit on a glossy surface
    // needs reconstruction. Reject taps on a different surface at silhouettes.
    float hit_d = 0.0f;
    if ((Flags & 1u) != 0u && roughness < 0.85f) {
        int2 half_size = int2((Width + 1u) >> 1u, (Height + 1u) >> 1u);
        int2 hc = int2(dtid.xy >> 1u);
        float center = gHitSnap.Load(int3(hc, 0)).x;
        if (isfinite(center) && center != 0.0f) {
            hit_d = min(abs(center), 10000.0f);
        } else if ((Flags & 128u) != 0u && valid_depth && r_out < 0.48f) {
            float geom_sum = 0.0f;
            float geom_w = 0.0f;
            float sky_w = 0.0f;
            int2 parity = int2(dtid.xy & 1u);
            int2 last_pixel = int2(Width - 1u, Height - 1u);
            [loop]
            for (int dy = -2; dy <= 2; ++dy) {
                [loop]
                for (int dx = -2; dx <= 2; ++dx) {
                    int2 q = hc + int2(dx, dy);
                    if (all(q == hc) || any(q < 0) || any(q >= half_size)) continue;
                    float d = abs(gHitSnap.Load(int3(q, 0)).x);
                    if (!isfinite(d) || d <= 0.001f) continue;
                    int3 surface = int3(min(2 * q + parity, last_pixel), 0);
                    float z = linear_depth(gDepth.Load(surface));
                    if (z <= 0.0f || abs(z - z_lin) > max(z_lin * 0.015f, 0.025f)) continue;
                    float4 material = gRT1.Load(surface);
                    if (abs((1.0f - material.x) - roughness) > 0.12f ||
                        dot(decode_oct24(material), n) < 0.9f) continue;
                    float w = 1.0f / (1.0f + 0.5f * float(dx * dx + dy * dy));
                    if (d >= 9000.0f) sky_w += w;
                    else { geom_sum += d * w; geom_w += w; }
                }
            }
            if (geom_w > 0.0f && geom_w >= sky_w) hit_d = geom_sum / geom_w;
            else if (sky_w > 0.0f) hit_d = 10000.0f;
        }
    }

    // Analytic GBuffer.SpecularMvec: virtual-reflection-point reprojection using
    // camera-relative previous view-projection matrix, hardware depth, and hit_d.
    // Strongest on sharp glossy reflections (< 0.22), fading smoothly to surface MVs
    // by roughness 0.42 so semi-rough floors do not get noisy parallax MV jumps.
    float2 surf_mv_raw = ((Flags & 2u) != 0u) ? gMotionVectors.Load(p) : float2(0, 0);
    if (!all(isfinite(surf_mv_raw))) surf_mv_raw = float2(0, 0);
    float2 spec_mv_raw = surf_mv_raw;
    if ((Flags & 2u) != 0u && valid_depth && hit_d > 0.001f && r_out < 0.42f) {
        float3 rel_pos = z_lin * ray_unnorm;
        float4 prev_surf_clip = rel_pos.x * PrevM0 + rel_pos.y * PrevM1 + rel_pos.z * PrevM2 + PrevM3;
        float4 prev_virt_clip;
        bool is_sky = (hit_d >= 9000.0f);
        if (is_sky) {
            prev_virt_clip = ray_dir.x * PrevM0 + ray_dir.y * PrevM1 + ray_dir.z * PrevM2;
        } else {
            float3 rel_virt = rel_pos + ray_dir * hit_d;
            prev_virt_clip = rel_virt.x * PrevM0 + rel_virt.y * PrevM1 + rel_virt.z * PrevM2 + PrevM3;
        }
        if (prev_surf_clip.w > 1e-4f && prev_virt_clip.w > 1e-4f) {
            float2 curr_px = float2(dtid.xy) + 0.5f;
            float2 prev_surf_ndc = prev_surf_clip.xy / prev_surf_clip.w;
            float2 prev_surf_px = float2(
                (prev_surf_ndc.x * 0.5f + 0.5f) * float(Width),
                (0.5f - prev_surf_ndc.y * 0.5f) * float(Height)
            );
            float2 prev_virt_ndc = prev_virt_clip.xy / prev_virt_clip.w;
            float2 prev_virt_px = float2(
                (prev_virt_ndc.x * 0.5f + 0.5f) * float(Width),
                (0.5f - prev_virt_ndc.y * 0.5f) * float(Height)
            );
            float2 surf_mv_px = surf_mv_raw * MvScale;
            float2 static_mv_px = prev_surf_px - curr_px;
            float2 virt_mv_px = prev_virt_px - curr_px;
            float2 obj_mv_px = surf_mv_px - static_mv_px;
            float dyn_w = is_sky ? 0.0f : saturate(z_lin / (z_lin + hit_d));
            float2 target_mv_px = virt_mv_px + obj_mv_px * dyn_w;
            float2 diff_px = target_mv_px - surf_mv_px;
            float max_delta = float(Width) * 0.5f;
            if (all(isfinite(target_mv_px)) && dot(diff_px, diff_px) <= max_delta * max_delta) {
                float spec_w = saturate((0.42f - r_out) / 0.20f);
                float2 out_mv_px = lerp(surf_mv_px, target_mv_px, spec_w);
                spec_mv_raw = out_mv_px * InvMvScale;
            }
        }
    }

    gDiffuseAlbedo[dtid.xy]       = float4(diffuse, 1.0f);
    gSpecularAlbedo[dtid.xy]      = float4(spec, 1.0f);
    gNormalRoughness[dtid.xy]     = float4(n_out, r_out);
    gSpecularHitDistance[dtid.xy] = hit_d;
    if ((Flags & 2u) != 0u) gSpecularMvec[dtid.xy] = spec_mv_raw;
}
"#;

static GIVEN_UP: OnceLock<String> = OnceLock::new();
static UNPACKED_COUNT: AtomicU64 = AtomicU64::new(0);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS-RR: G-buffer unpack pass given up for the run; falling back to DLSS-SR: {why}");
    }
}

struct UnpackTargets {
    size: [u32; 2],
    diffuse: ID3D12Resource,
    specular: ID3D12Resource,
    normal_roughness: ID3D12Resource,
    hit_distance: ID3D12Resource,
    spec_mvec: Option<ID3D12Resource>,
    requested_mv: bool,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for UnpackTargets {}
unsafe impl Sync for UnpackTargets {}

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    used: AtomicU32,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    targets: [Mutex<Option<Arc<UnpackTargets>>>; RING_SLOTS as usize],
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| Pass::new(device).map_err(|e| give_up(format!("init failed ({e})"))).ok())
        .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        use windows::core::s;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 6,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 5,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 6,
            },
        ];
        let params = [
            crate::host::root_param_constants(0, 40),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let code = crate::host::compile(UNPACK_HLSL, s!("main"), s!("cs_5_1"))?;
        // SAFETY: live descriptors, bytecode, and device.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pipeline: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: TOTAL_VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                used: AtomicU32::new(0),
                root,
                pipeline,
                targets: [const { Mutex::new(None) }; RING_SLOTS as usize],
            })
        }
    }

    fn targets(&self, index: u32, device: &ID3D12Device, size: [u32; 2], want_mv: bool) -> Option<Arc<UnpackTargets>> {
        let mut slot = self.targets[index as usize].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = slot.as_ref().filter(|t| t.size == size && t.requested_mv == want_mv) {
            return Some(t.clone());
        }
        let made = (|| -> windows::core::Result<UnpackTargets> {
            Ok(UnpackTargets {
                size,
                diffuse: make_texture(device, size, DXGI_FORMAT_R16G16B16A16_FLOAT, true)?,
                specular: make_texture(device, size, DXGI_FORMAT_R16G16B16A16_FLOAT, true)?,
                normal_roughness: make_texture(device, size, DXGI_FORMAT_R16G16B16A16_FLOAT, true)?,
                hit_distance: make_texture(device, size, DXGI_FORMAT_R16_FLOAT, true)?,
                requested_mv: want_mv,
                spec_mvec: if want_mv {
                    make_texture(device, size, DXGI_FORMAT_R16G16_FLOAT, true)
                        .inspect_err(|e| tracing::warn!("DLSS-RR: optional motion allocation failed; using hit distance ({e})")).ok()
                } else {
                    None
                },
            })
        })();
        match made {
            Ok(t) => {
                let arc = Arc::new(t);
                *slot = Some(arc.clone());
                tracing::info!(
                    size = format_args!("{}x{}", size[0], size[1]),
                    spec_mvec = arc.spec_mvec.is_some(), "DLSS-RR: guide textures created"
                );
                Some(arc)
            }
            Err(e) => {
                give_up(format!("unpacked G-buffer allocation {}x{} ({e})", size[0], size[1]));
                None
            }
        }
    }
}

struct Lease {
    pass: &'static Pass,
    index: u32,
}

impl Lease {
    fn take(pass: &'static Pass) -> Option<Self> {
        let used = pass.used.fetch_update(Relaxed, Relaxed, |used| {
            let index = used.trailing_ones();
            (index < RING_SLOTS).then(|| used | (1 << index))
        }).ok()?;
        Some(Self { pass, index: used.trailing_ones() })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.pass.used.fetch_and(!(1 << self.index), Relaxed);
    }
}

/// Unpacked G-buffer resources ready for NGX `NVSDK_NGX_Feature_RayReconstruction`.
pub(crate) struct Unpacked {
    pub diffuse: *mut c_void,
    pub specular: *mut c_void,
    pub normal_roughness: *mut c_void,
    pub hit_distance: Option<*mut c_void>,
    pub spec_mvec: Option<*mut c_void>,
    _hold: Arc<UnpackTargets>,
}

/// Unpacks the title's G-buffer (`RT0..RT2`) and optional `SpecularHitDistance`
/// snapshot on `list`, immediately before DLSS-RR evaluation.
pub(crate) fn unpack(
    list: &HostList,
    state: &mut crate::draw::State,
    vectors: This,
    depth: This,
    render: [u32; 2],
    view: &crate::dlssfg::ViewFrame,
    previous: Option<&crate::dlssfg::ViewFrame>,
    motion_scale: Option<[f32; 2]>,
    options: u32,
) -> Option<Unpacked> {
    if GIVEN_UP.get().is_some() || render[0] == 0 || render[1] == 0 {
        return None;
    }
    let Some([t_rt0, t_rt1, t_rt2]) = lookup_gbuffer(vectors, depth) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!("DLSS-RR: waiting for 6-MRT G-buffer matching (vectors, depth); using DLSS-SR meanwhile");
        }
        return None;
    };
    let (Some(rt0), Some(rt1), Some(rt2)) = (
        crate::dlss::input_resource(list, t_rt0),
        crate::dlss::input_resource(list, t_rt1),
        crate::dlss::input_resource(list, t_rt2),
    ) else {
        return None;
    };
    // The UNORM views must be compatible with all three title resources.
    for texture in [rt0, rt1, rt2] {
        let desc = unsafe { texture.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.SampleDesc.Count != 1
            || desc.Width < u64::from(render[0])
            || desc.Height < render[1]
            || !matches!(desc.Format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS)
        {
            return None;
        }
    }
    let host = crate::host::host()?;
    let pass = pass(&host.device)?;
    let lease = Lease::take(pass)?;
    let hit_snap = take_hit_snap(vectors, depth).filter(|snap| {
        let desc = unsafe { snap.0.GetDesc() };
        desc.Width >= u64::from(render[0].div_ceil(2)) && desc.Height >= render[1].div_ceil(2)
    });
    let has_hit = hit_snap.is_some();

    let slot = lease.index * VIEWS_PER_PASS;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + at) * pass.step) as usize };
    // The primary depth/MV resources were made readable by the caller. Optional
    // guides are omitted if the available SRV/extent is unsuitable.
    let inputs_ok = |r: &ID3D12Resource| {
        let desc = unsafe { r.GetDesc() };
        desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1
            && desc.SampleDesc.Count == 1 && desc.Width >= u64::from(render[0]) && desc.Height >= render[1]
            && !desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    };
    let want_mv = options & SPEC_MV != 0;
    let need_mv_input = want_mv && has_hit && previous.is_some() && motion_scale.is_some();
    let need_depth = options & FILTER_GUIDES != 0 || (has_hit && options & FILL_HIT != 0) || need_mv_input;
    let depth_resource = need_depth.then(|| crate::resource::host_resource(depth)).flatten().filter(|r| inputs_ok(r));
    let depth_fmt = depth_resource.and_then(|r| depth_srv_format(unsafe { r.GetDesc() }.Format));
    let mv_resource = need_mv_input.then(|| crate::resource::host_resource(vectors)).flatten().filter(|r| inputs_ok(r));
    let mv_fmt = mv_resource.and_then(|r| mv_srv_format(unsafe { r.GetDesc() }.Format));
    let previous_matrix = previous.map(|p| view.cam_rel_to_prev_clip(p))
        .filter(|m| m.iter().flatten().all(|component| component.is_finite()));
    let motion_scale = motion_scale.filter(|s| s.iter().all(|v| v.is_finite() && *v != 0.0 && v.recip().is_finite()));
    let targets = pass.targets(lease.index, &host.device, render, want_mv)?;
    let has_spec_mv = targets.spec_mvec.is_some() && has_hit && depth_fmt.is_some() && mv_fmt.is_some()
        && previous_matrix.is_some() && motion_scale.is_some();
    let pm = previous_matrix.unwrap_or([[0.0; 4]; 4]);
    let [sx, sy] = motion_scale.unwrap_or([1.0; 2]);
    let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let srv_unorm = srv_desc(DXGI_FORMAT_R8G8B8A8_UNORM);
    let srv_rgba16f = srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT);
    let srv_depth = srv_desc(depth_fmt.unwrap_or(DXGI_FORMAT_R32_FLOAT));
    let srv_mv = srv_desc(mv_fmt.unwrap_or(DXGI_FORMAT_R16G16_FLOAT));
    let uav_desc = |format: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let uav_rgba16f = uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT);
    let uav_r16f = uav_desc(DXGI_FORMAT_R16_FLOAT);
    let uav_rg16f = uav_desc(DXGI_FORMAT_R16G16_FLOAT);
    let l = &list.list;
    crate::cardzones::own(list, "layer: DLSS-RR G-buffer unpack");
    let flags = u32::from(has_hit) | (u32::from(has_spec_mv) << 1) | (1 << 2)
        | (u32::from(view.depth_inverted) << 3) | (u32::from(depth_fmt.is_some()) << 4)
        | (options & (FILTER_GUIDES | ENV_BRDF | FILL_HIT));
    let constants: [u32; 40] = [
        render[0],
        render[1],
        flags,
        0,
        sx.to_bits(),
        sy.to_bits(),
        (1.0f32 / sx).to_bits(),
        (1.0f32 / sy).to_bits(),
        view.near.to_bits(),
        view.far.to_bits(),
        view.inv_sx.to_bits(),
        view.inv_sy.to_bits(),
        view.cam_right[0].to_bits(),
        view.cam_right[1].to_bits(),
        view.cam_right[2].to_bits(),
        0,
        view.cam_up[0].to_bits(),
        view.cam_up[1].to_bits(),
        view.cam_up[2].to_bits(),
        0,
        view.cam_back[0].to_bits(),
        view.cam_back[1].to_bits(),
        view.cam_back[2].to_bits(),
        0,
        pm[0][0].to_bits(), pm[0][1].to_bits(), pm[0][2].to_bits(), pm[0][3].to_bits(),
        pm[1][0].to_bits(), pm[1][1].to_bits(), pm[1][2].to_bits(), pm[1][3].to_bits(),
        pm[2][0].to_bits(), pm[2][1].to_bits(), pm[2][2].to_bits(), pm[2][3].to_bits(),
        pm[3][0].to_bits(), pm[3][1].to_bits(), pm[3][2].to_bits(), pm[3][3].to_bits(),
    ];
    // SAFETY: the list retains all live SRVs and output textures. Missing inputs
    // use typed null descriptors; only bound outputs are written and transitioned.
    unsafe {
        host.device.CreateShaderResourceView(rt0, Some(&srv_unorm), cpu(0));
        host.device.CreateShaderResourceView(rt1, Some(&srv_unorm), cpu(1));
        host.device.CreateShaderResourceView(rt2, Some(&srv_unorm), cpu(2));
        let hit_srv_res = hit_snap.as_ref().map(|snap| &snap.0);
        host.device.CreateShaderResourceView(hit_srv_res, Some(&srv_rgba16f), cpu(3));
        host.device.CreateShaderResourceView(depth_resource.filter(|_| depth_fmt.is_some()), Some(&srv_depth), cpu(4));
        host.device.CreateShaderResourceView(mv_resource.filter(|_| has_spec_mv), Some(&srv_mv), cpu(5));
        host.device.CreateUnorderedAccessView(&targets.diffuse, None::<&ID3D12Resource>, Some(&uav_rgba16f), cpu(6));
        host.device.CreateUnorderedAccessView(&targets.specular, None::<&ID3D12Resource>, Some(&uav_rgba16f), cpu(7));
        host.device.CreateUnorderedAccessView(
            &targets.normal_roughness,
            None::<&ID3D12Resource>,
            Some(&uav_rgba16f),
            cpu(8),
        );
        host.device.CreateUnorderedAccessView(&targets.hit_distance, None::<&ID3D12Resource>, Some(&uav_r16f), cpu(9));
        host.device.CreateUnorderedAccessView(targets.spec_mvec.as_ref().filter(|_| has_spec_mv), None::<&ID3D12Resource>, Some(&uav_rg16f), cpu(10));
        l.ResourceBarrier(&[
            transition(&targets.diffuse, REST_STATE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&targets.specular, REST_STATE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&targets.normal_roughness, REST_STATE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&targets.hit_distance, REST_STATE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        if let Some(mv) = targets.spec_mvec.as_ref().filter(|_| has_spec_mv) {
            l.ResourceBarrier(&[transition(mv, REST_STATE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pipeline);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) });
        l.Dispatch(render[0].div_ceil(8), render[1].div_ceil(8), 1);
        if let Some(mv) = targets.spec_mvec.as_ref().filter(|_| has_spec_mv) {
            l.ResourceBarrier(&[transition(mv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST_STATE)]);
        }
        l.ResourceBarrier(&[
            transition(&targets.diffuse, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST_STATE),
            transition(&targets.specular, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST_STATE),
            transition(&targets.normal_roughness, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST_STATE),
            transition(&targets.hit_distance, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST_STATE),
        ]);
    }
    if let Some(snap) = hit_snap {
        list.hold(Box::new(snap.clone()));
    }
    list.hold(Box::new(targets.clone()));
    list.hold(Box::new(lease));
    state.after_foreign(list);
    if UNPACKED_COUNT.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            render = format_args!("{}x{}", render[0], render[1]),
            has_hit_distance = has_hit,
            "DLSS-RR: first G-buffer unpack pass recorded"
        );
    }
    if has_hit && !has_spec_mv {
        static HIT_BOUND: AtomicBool = AtomicBool::new(false);
        if !HIT_BOUND.swap(true, Relaxed) {
            tracing::info!(
                render = format_args!("{}x{}", render[0], render[1]),
                "DLSS-RR: first SpecularHitDistance bound to NGX"
            );
        }
    }
    if has_spec_mv {
        static MV_BOUND: AtomicBool = AtomicBool::new(false);
        if !MV_BOUND.swap(true, Relaxed) { tracing::info!("DLSS-RR: first analytic SpecularMvec recorded"); }
    }
    Some(Unpacked {
        diffuse: targets.diffuse.as_raw(),
        specular: targets.specular.as_raw(),
        normal_roughness: targets.normal_roughness.as_raw(),
        hit_distance: has_hit.then(|| targets.hit_distance.as_raw()),
        spec_mvec: targets.spec_mvec.as_ref().filter(|_| has_spec_mv).map(ID3D12Resource::as_raw),
        _hold: targets,
    })
}
