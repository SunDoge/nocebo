//! Read the decoded frame's side data, using offsets from the installed FFmpeg ABI.
#[allow(
    dead_code,
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case
)]
mod av {
    include!(concat!(env!("OUT_DIR"), "/metadata.rs"));
}
use crate::{
    Error, Result,
    ff::frame::{Video, side_data::Type},
};
use av::*;
use nocebo::dovi::{Curve, Metadata, Segment};

fn invalid(reason: &'static str) -> Error {
    Error::Metadata { reason }
}

// Only the integer-only bindgen structs below implement this trait. All bit
// patterns are valid (C enums use integer aliases). Do not form unaligned refs.
trait Record: Copy {
    fn read(bytes: &[u8], start: usize) -> Option<Self> {
        let region = bytes.get(start..)?.get(..size_of::<Self>())?;
        // SAFETY: the complete struct lies inside the side-data slice.
        Some(unsafe { region.as_ptr().cast::<Self>().read_unaligned() })
    }
}
impl Record for AVMasteringDisplayMetadata {}
impl Record for AVContentLightMetadata {}
impl Record for AVDOVIMetadata {}
impl Record for AVDOVIRpuDataHeader {}
impl Record for AVDOVIDataMapping {}
impl Record for AVDOVIColorMetadata {}

pub fn peak_nits(frame: &Video) -> Option<u16> {
    let cll = frame
        .side_data(Type::ContentLightLevel)
        .and_then(|v| AVContentLightMetadata::read(v.data(), 0))
        .map(|v| v.MaxCLL)
        .filter(|v| (1..=10000).contains(v));
    if let Some(peak) = cll {
        return Some(peak as u16);
    }
    let side = frame.side_data(Type::MasteringDisplayMetadata)?;
    let m = AVMasteringDisplayMetadata::read(side.data(), 0)?;
    let q = m.max_luminance;
    let peak = (q.num as f64 / q.den as f64).round();
    (m.has_luminance != 0 && (1.0..=10000.).contains(&peak)).then_some(peak as u16)
}
/// Single-layer mapping. A required enhancement layer cannot be inferred from
/// the base frame, so reject it instead of silently applying the wrong mapping.
pub fn dolby_vision(frame: &Video) -> Result<Option<Metadata>> {
    frame
        .side_data(Type::DOVI_METADATA)
        .map(|v| decode(v.data()))
        .transpose()
}
fn decode(bytes: &[u8]) -> Result<Metadata> {
    let m = AVDOVIMetadata::read(bytes, 0).ok_or_else(|| invalid("DOVI offsets"))?;
    let h =
        AVDOVIRpuDataHeader::read(bytes, m.header_offset).ok_or_else(|| invalid("DOVI header"))?;
    let map =
        AVDOVIDataMapping::read(bytes, m.mapping_offset).ok_or_else(|| invalid("DOVI mapping"))?;
    let c =
        AVDOVIColorMetadata::read(bytes, m.color_offset).ok_or_else(|| invalid("DOVI colors"))?;
    if h.disable_residual_flag == 0 && map.nlq_method_idc != AVDOVINLQMethod_AV_DOVI_NLQ_NONE {
        return Err(invalid("Dolby Vision enhancement layer required"));
    }
    if !(8..=16).contains(&h.bl_bit_depth) || h.coef_log2_denom > 63 {
        return Err(invalid("DOVI precision"));
    }
    let max = (1u32 << h.bl_bit_depth) - 1;
    let scale = |v: i64| (v as f64 / (1u64 << h.coef_log2_denom) as f64) as f32;
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for (parts, curve) in channels.iter_mut().zip(&map.curves) {
        let n = usize::from(curve.num_pivots);
        if n == 0 {
            continue;
        }
        if !(2..=9).contains(&n)
            || curve.pivots[..n].windows(2).any(|w| w[0] >= w[1])
            || u32::from(curve.pivots[n - 1]) > max
        {
            return Err(invalid("DOVI pivots"));
        }
        for i in 0..n - 1 {
            let start = f32::from(curve.pivots[i]) / max as f32;
            let segment = match curve.mapping_idc[i] {
                0 if matches!(curve.poly_order[i], 1 | 2) => {
                    let mut coefs = curve.poly_coef[i].map(scale);
                    if curve.poly_order[i] == 1 {
                        coefs[2] = 0.;
                    }
                    Curve::Polynomial(coefs)
                }
                1 if (1..=3).contains(&curve.mmr_order[i]) => Curve::Mmr {
                    constant: scale(curve.mmr_constant[i]),
                    orders: curve.mmr_coef[i][..usize::from(curve.mmr_order[i])]
                        .iter()
                        .map(|row| row.map(scale))
                        .collect(),
                },
                _ => return Err(invalid("DOVI polynomial or MMR order")),
            };
            parts.push(Segment {
                start,
                curve: segment,
            });
        }
    }
    let rational = |q: AVRational| q.num as f32 / q.den as f32;
    let matrix = |v: [AVRational; 9]| {
        std::array::from_fn(|i| std::array::from_fn(|j| rational(v[3 * i + j])))
    };
    let result = Metadata {
        channels,
        nonlinear: matrix(c.ycc_to_rgb_matrix),
        offset: c.ycc_to_rgb_offset.map(rational),
        linear: matrix(c.rgb_to_lms_matrix),
        nlq: None,
    };
    if !result
        .nonlinear
        .iter()
        .flatten()
        .chain(&result.offset)
        .chain(result.linear.iter().flatten())
        .all(|x| x.is_finite())
    {
        return Err(invalid("DOVI matrix denominator"));
    }
    Ok(result)
}

/// Read per-frame crop and quarter-turn display orientation. Stream-level
/// display matrices can be supplied if the frame carries no override.
pub fn geometry(frame: &Video, stream_matrix: Option<[i32; 9]>) -> Result<nocebo::Geometry> {
    use nocebo::Rotation;
    let mut g = nocebo::Geometry::default();
    // SAFETY: these fields belong to the borrowed AVFrame.
    let f = unsafe { &*frame.as_ptr() };
    let [left, top, right, bottom] = [f.crop_left, f.crop_top, f.crop_right, f.crop_bottom];
    if left | top | right | bottom != 0 {
        let extent = |n: u32, a: usize, b: usize| {
            (n as usize)
                .checked_sub(a)
                .and_then(|x| x.checked_sub(b))
                .filter(|&x| x > 0)
                .ok_or_else(|| invalid("empty crop"))
        };
        let w = extent(frame.width(), left, right)?;
        let h = extent(frame.height(), top, bottom)?;
        g.crop = Some([left as u32, top as u32, w as u32, h as u32]);
    }
    let matrix = if let Some(data) = frame.side_data(Type::DisplayMatrix) {
        let bytes = data
            .data()
            .get(..36)
            .ok_or_else(|| invalid("display matrix"))?;
        Some(std::array::from_fn(|i| {
            i32::from_ne_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
        }))
    } else {
        stream_matrix
    };
    if let Some(mut m) = matrix {
        let det = i64::from(m[0]) * i64::from(m[4]) - i64::from(m[1]) * i64::from(m[3]);
        if det == 0 {
            return Err(invalid("singular display matrix"));
        }
        if det < 0 {
            g.flip_x = true;
            for i in [0, 3] {
                m[i] = m[i]
                    .checked_neg()
                    .ok_or_else(|| invalid("display matrix"))?;
            }
        }
        // SAFETY: FFmpeg reads exactly nine i32 entries.
        let degrees = unsafe { -crate::ff::ffi::av_display_rotation_get(m.as_ptr()) };
        let turns = (degrees / 90.).round();
        if !degrees.is_finite() || (degrees - 90. * turns).abs() > 0.1 {
            return Err(invalid("non-quarter-turn rotation"));
        }
        g.rotation = [
            Rotation::None,
            Rotation::Cw90,
            Rotation::Cw180,
            Rotation::Cw270,
        ][(turns as i32).rem_euclid(4) as usize];
    }
    Ok(g)
}

/// Progressive frames produce one presentation. Interlaced frames produce
/// two, in display order, with parity referring to the uncropped image.
pub fn field_order(frame: &Video) -> &'static [nocebo::Field] {
    use nocebo::Field::*;
    // SAFETY: read-only access to the flags in this borrowed frame.
    let flags = unsafe { (*frame.as_ptr()).flags };
    if flags & crate::ff::ffi::AV_FRAME_FLAG_INTERLACED != 0 {
        return if flags & crate::ff::ffi::AV_FRAME_FLAG_TOP_FIELD_FIRST != 0 {
            &[Top, Bottom]
        } else {
            &[Bottom, Top]
        };
    }
    if !frame.is_interlaced() {
        &[Both]
    } else if frame.is_top_first() {
        &[Top, Bottom]
    } else {
        &[Bottom, Top]
    }
}

/// One display interval in seconds. Both fields reuse the same decoded frame.
#[derive(Clone, Copy, Debug)]
pub struct Presentation {
    pub pts: f64,
    pub duration: f64,
    pub geometry: nocebo::Geometry,
}

/// Split interlaced frames into display intervals. Use Bob at discontinuities
/// and whenever compatible temporal neighbors are unavailable.
pub fn presentations(
    frame: &Video,
    pts: f64,
    duration: f64,
    stream_matrix: Option<[i32; 9]>,
    method: nocebo::Deinterlace,
    neighbors_ready: bool,
) -> Result<impl ExactSizeIterator<Item = Presentation> + use<>> {
    if !pts.is_finite() || !duration.is_finite() || duration <= 0. || !(pts + duration).is_finite()
    {
        return Err(nocebo::Error::Timestamp.into());
    }
    let mut g = geometry(frame, stream_matrix)?;
    let order = field_order(frame);
    g.bottom_first = order[0] == nocebo::Field::Bottom;
    if neighbors_ready && order.len() == 2 {
        g.deinterlace = method;
    }
    let interval = duration / order.len() as f64;
    Ok(order
        .iter()
        .enumerate()
        .map(move |(i, &field)| Presentation {
            pts: pts + i as f64 * interval,
            duration: interval,
            geometry: nocebo::Geometry { field, ..g },
        }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff;
    #[test]
    fn double_rate_parity_and_seek_fallback() {
        use nocebo::{Deinterlace, Field};
        let mut v = Video::new(ff::format::Pixel::YUV420P, 16, 16);
        // SAFETY: the test owns the AVFrame.
        unsafe {
            (*v.as_mut_ptr()).flags |= ff::ffi::AV_FRAME_FLAG_INTERLACED;
        }
        let fields = presentations(&v, 1., 0.04, None, Deinterlace::Bwdif, true)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].geometry.field, Field::Bottom);
        assert_eq!(fields[1].geometry.field, Field::Top);
        assert!(fields[1].geometry.bottom_first);
        assert_eq!(fields[1].geometry.deinterlace, Deinterlace::Bwdif);
        assert_eq!(fields[1].pts, 1.02);
        assert_eq!(fields[0].duration, 0.02);
        let first = presentations(&v, 0., 0.04, None, Deinterlace::Bwdif, false)
            .unwrap()
            .next()
            .unwrap();
        assert_eq!(first.geometry.deinterlace, Deinterlace::Bob);
    }
    #[test]
    fn mastering_and_content_light_precedence() {
        let mut video = Video::empty();
        // SAFETY: fresh AVFrame side data is FFmpeg-aligned and sized for the struct.
        unsafe {
            let side = video
                .new_side_data(
                    Type::MasteringDisplayMetadata,
                    size_of::<AVMasteringDisplayMetadata>(),
                )
                .unwrap();
            let m = (*side.as_ptr()).data.cast::<AVMasteringDisplayMetadata>();
            m.write(AVMasteringDisplayMetadata {
                has_luminance: 1,
                max_luminance: AVRational { num: 2000, den: 1 },
                ..Default::default()
            });
            assert_eq!(peak_nits(&video), Some(2000));
            let side = video
                .new_side_data(Type::ContentLightLevel, size_of::<AVContentLightMetadata>())
                .unwrap();
            let c = (*side.as_ptr()).data.cast::<AVContentLightMetadata>();
            c.write(AVContentLightMetadata {
                MaxCLL: 1200,
                MaxFALL: 300,
            });
            assert_eq!(peak_nits(&video), Some(1200));
            (*c).MaxCLL = 0;
            assert_eq!(peak_nits(&video), Some(2000));
        }
    }

    #[test]
    fn dovi_offsets_curves_and_truncation() {
        let mut video = Video::new(ff::format::Pixel::YUV420P10LE, 16, 16);
        // SAFETY: use the linked library's allocator and its own offsets.
        // Transfer an exact copy into an independently owned AVFrame block.
        unsafe {
            let mut len = 0;
            let raw = av_dovi_metadata_alloc(&mut len);
            assert!(!raw.is_null());
            let ptr = raw.cast::<u8>();
            let header = &mut *ptr.add((*raw).header_offset).cast::<AVDOVIRpuDataHeader>();
            header.bl_bit_depth = 10;
            header.coef_log2_denom = 8;
            header.disable_residual_flag = 1;
            let map = &mut *ptr.add((*raw).mapping_offset).cast::<AVDOVIDataMapping>();
            for curve in &mut map.curves {
                curve.num_pivots = 2;
                curve.pivots[1] = 1023;
                curve.poly_order[0] = 1;
                curve.poly_coef[0] = [0, 256, 0];
            }
            map.curves[1].mapping_idc[0] = 1;
            map.curves[1].mmr_order[0] = 1;
            map.curves[1].mmr_coef[0][0][1] = 256;
            let color = &mut *ptr.add((*raw).color_offset).cast::<AVDOVIColorMetadata>();
            color.ycc_to_rgb_matrix = std::array::from_fn(|i| AVRational {
                num: i32::from(i % 4 == 0),
                den: 1,
            });
            color.rgb_to_lms_matrix = color.ycc_to_rgb_matrix;
            color.ycc_to_rgb_offset = [AVRational { num: 0, den: 1 }; 3];
            let side = video.new_side_data(Type::DOVI_METADATA, len).unwrap();
            let dst = (*side.as_ptr()).data;
            ptr.copy_to_nonoverlapping(dst, len);
            ff::ffi::av_free(ptr.cast());
            let m = dolby_vision(&video).unwrap().unwrap();
            assert!(matches!(
                m.channels[0][0].curve,
                Curve::Polynomial([0., 1., 0.])
            ));
            let Curve::Mmr { orders, .. } = &m.channels[1][0].curve else {
                panic!()
            };
            assert_eq!(orders[0][1], 1.);
            (*dst.cast::<AVDOVIMetadata>()).mapping_offset = usize::MAX;
            assert!(dolby_vision(&video).is_err());
            assert!(decode(&[0; 4]).is_err());
        }
    }
}
