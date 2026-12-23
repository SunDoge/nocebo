use crate::{Error, Program, Schedule, Size, Stage};
use crate::{PlaybackSchedule, Viewport};
use pliron::{
    builtin::{
        op_interfaces::{NOpdsInterface, NResultsInterface, SingleBlockRegionInterface},
        ops::ModuleOp,
    },
    context::{Context, Ptr},
    derive::{pliron_op, pliron_type},
    ident,
    irbuild::IRStatus,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::{Operation, verify_operation},
    pass::{AnalysisManager, Pass, PassResult, Passes},
    printable::Printable,
    r#type::{TypeHandle, Typed},
    value::Value,
};
fn compiler(e: impl std::fmt::Display) -> Error {
    Error::Compiler {
        message: e.to_string(),
    }
}

#[pliron_type(name = "video.image", format, generate_get = true, verifier = "succ")]
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
struct ImageType {
    width: u32,
    height: u32,
    domain: u32,
}
const SOURCE: u32 = 0;
const LINEAR: u32 = 1;
const DISPLAY: u32 = 2;
const ENCODED: u32 = 3;
type Node = Ptr<Operation>;

macro_rules! define {
    ($ty:ident,$name:literal,$n:literal,$m:literal)=>{
        #[pliron_op(name=$name,format,interfaces=[NOpdsInterface<$n>,NResultsInterface<$m>],verifier="succ")]
        struct $ty;
    }
}
define!(Input, "video.input", 0, 1);
define!(Decode, "video.decode", 1, 1);
define!(DecodeEffects, "video.decode_effects", 1, 1);
define!(Transform, "video.transform", 1, 1);
define!(Peak, "video.measure_peak", 1, 1);
define!(Ewa, "video.ewa", 1, 1);
define!(EncodeEffects, "video.encode_effects", 1, 1);
define!(Resize, "video.resize", 1, 1);
define!(Tone, "video.display", 1, 1);
define!(Encode, "video.encode", 1, 1);
define!(Place, "video.place", 1, 1);
define!(Overlay, "video.overlay_linear", 1, 1);
define!(Dither, "video.dither", 1, 1);
define!(Present, "video.present", 1, 0);
define!(Output, "video.output", 1, 0);
define!(DisplayMap, "video.display_encode", 1, 1);
define!(Direct, "video.direct", 1, 1);

fn ty(ctx: &mut Context, [w, h]: Size, domain: u32) -> TypeHandle {
    ImageType::get(ctx, w, h, domain).into()
}
fn result(ctx: &Context, n: Node) -> Value {
    n.deref(ctx).get_result(0)
}
fn input(ctx: &Context, n: Node) -> Value {
    n.deref(ctx).get_operand(0)
}
fn is<T: Op>(ctx: &Context, n: Node) -> bool {
    Operation::get_op::<T>(n, ctx).is_some()
}
fn nodes(ctx: &Context, root: Node) -> Vec<Node> {
    let module = Operation::get_op::<ModuleOp>(root, ctx).unwrap();
    module.get_body(ctx, 0).deref(ctx).iter(ctx).collect()
}
fn build(ctx: &mut Context, program: Program, screen: Option<Viewport>) -> Node {
    let Program {
        source: src,
        target: dst,
        transform,
        detect_peak,
        ewa,
        extended_decode,
        extended_encode,
    } = program;
    let module = ModuleOp::new(ctx, ident!("video"));
    let mut args = vec![];
    let before_scale = transform.unwrap_or(src);
    let decode = if extended_decode {
        DecodeEffects::get_concrete_op_info()
    } else {
        Decode::get_concrete_op_info()
    };
    let encode = if extended_encode {
        EncodeEffects::get_concrete_op_info()
    } else {
        Encode::get_concrete_op_info()
    };
    let resize = if ewa {
        Ewa::get_concrete_op_info()
    } else {
        Resize::get_concrete_op_info()
    };
    let canvas = screen.map_or(dst, |v| v.size);
    for (info, size, domain) in [
        Some((Input::get_concrete_op_info(), src, SOURCE)),
        Some((decode, src, LINEAR)),
        transform.map(|size| (Transform::get_concrete_op_info(), size, LINEAR)),
        detect_peak.then(|| (Peak::get_concrete_op_info(), before_scale, LINEAR)),
        Some((resize, dst, LINEAR)),
        Some((Tone::get_concrete_op_info(), dst, DISPLAY)),
        screen.map(|_| (Place::get_concrete_op_info(), canvas, DISPLAY)),
        screen
            .filter(|v| v.overlay)
            .map(|_| (Overlay::get_concrete_op_info(), canvas, DISPLAY)),
        Some((encode, canvas, ENCODED)),
        screen
            .filter(|v| v.dither)
            .map(|_| (Dither::get_concrete_op_info(), canvas, ENCODED)),
    ]
    .into_iter()
    .flatten()
    {
        let t = ty(ctx, size, domain);
        let op = Operation::new(ctx, info, vec![t], args, vec![], 0);
        module.append_operation(ctx, op, 0);
        args = vec![result(ctx, op)];
    }
    let sink = if screen.is_some() {
        Present::get_concrete_op_info()
    } else {
        Output::get_concrete_op_info()
    };
    let out = Operation::new(ctx, sink, vec![], args, vec![], 0);
    module.append_operation(ctx, out, 0);
    module.get_operation()
}

enum Rewrite {
    Identity,
    Fuse,
}
impl Pass for Rewrite {
    fn name(&self) -> &str {
        match self {
            Self::Identity => "remove_identity_resize",
            Self::Fuse => "fuse_display",
        }
    }
    fn run(
        &mut self,
        root: Node,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> pliron::result::Result<PassResult> {
        let mut report = PassResult::default();
        for op in nodes(ctx, root) {
            match self {
                Self::Identity if is::<Resize>(ctx, op) || is::<Ewa>(ctx, op) => {
                    let v = input(ctx, op);
                    let out = result(ctx, op);
                    if v.get_type(ctx) != out.get_type(ctx) {
                        continue;
                    }
                    out.replace_all_uses_with(ctx, &v);
                    Operation::erase(op, ctx);
                }
                Self::Fuse if is::<Encode>(ctx, op) || is::<EncodeEffects>(ctx, op) => {
                    let Some(tone) = input(ctx, op).defining_op() else {
                        continue;
                    };
                    if !is::<Tone>(ctx, tone) || result(ctx, tone).num_uses(ctx) != 1 {
                        continue;
                    }
                    let v = input(ctx, tone);
                    let decode = v.defining_op().filter(|&n| {
                        is::<Encode>(ctx, op) && is::<Decode>(ctx, n) && v.num_uses(ctx) == 1
                    });
                    let (info, arg) = match decode {
                        Some(n) => (Direct::get_concrete_op_info(), input(ctx, n)),
                        None => (DisplayMap::get_concrete_op_info(), v),
                    };
                    let out = result(ctx, op);
                    let t = out.get_type(ctx);
                    let fused = Operation::new(ctx, info, vec![t], vec![arg], vec![], 0);
                    fused.insert_before(ctx, op);
                    out.replace_all_uses_with(ctx, &result(ctx, fused));
                    Operation::erase(op, ctx);
                    Operation::erase(tone, ctx);
                    if let Some(n) = decode {
                        Operation::erase(n, ctx);
                    }
                }
                _ => continue,
            }
            report.ir_changed = IRStatus::Changed;
        }
        Ok(report)
    }
}

fn image(ctx: &Context, n: Node) -> Result<ImageType, Error> {
    let t = result(ctx, n).get_type(ctx);
    t.deref(ctx)
        .downcast_ref::<ImageType>()
        .copied()
        .ok_or(Error::Image)
}

// This dialect accepts a single linear chain. Check color domains as well as
// the structural constraints pliron verifies for operation operands/results.
fn verify(ctx: &Context, root: Node) -> Result<(), Error> {
    verify_operation(root, ctx).map_err(compiler)?;
    let ops = nodes(ctx, root);
    let mut prev = None;
    for &n in &ops {
        if is::<Input>(ctx, n) {
            if prev.is_some() || image(ctx, n)?.domain != SOURCE {
                return Err(Error::Program);
            }
        } else {
            let prior = prev.ok_or(Error::Program)?;
            if input(ctx, n) != result(ctx, prior) {
                return Err(Error::Program);
            }
            let src = image(ctx, prior)?;
            if is::<Output>(ctx, n) || is::<Present>(ctx, n) {
                return if Some(&n) == ops.last() && src.domain == ENCODED {
                    Ok(())
                } else {
                    Err(Error::Program)
                };
            }
            let (from, to) = if is::<Decode>(ctx, n) || is::<DecodeEffects>(ctx, n) {
                (SOURCE, LINEAR)
            } else if is::<Resize>(ctx, n)
                || is::<Ewa>(ctx, n)
                || is::<Transform>(ctx, n)
                || is::<Peak>(ctx, n)
            {
                (LINEAR, LINEAR)
            } else if is::<Place>(ctx, n) || is::<Overlay>(ctx, n) {
                (DISPLAY, DISPLAY)
            } else if is::<Dither>(ctx, n) {
                (ENCODED, ENCODED)
            } else if is::<Tone>(ctx, n) {
                (LINEAR, DISPLAY)
            } else if is::<Encode>(ctx, n) || is::<EncodeEffects>(ctx, n) {
                (DISPLAY, ENCODED)
            } else if is::<Direct>(ctx, n) {
                (SOURCE, ENCODED)
            } else if is::<DisplayMap>(ctx, n) {
                (LINEAR, ENCODED)
            } else {
                return Err(Error::Program);
            };
            let dst = image(ctx, n)?;
            if (src.domain, dst.domain) != (from, to)
                || (!is::<Resize>(ctx, n)
                    && !is::<Ewa>(ctx, n)
                    && !is::<Transform>(ctx, n)
                    && !is::<Place>(ctx, n)
                    && (src.width, src.height) != (dst.width, dst.height))
            {
                return Err(Error::Image);
            }
        }
        let ty = image(ctx, n)?;
        if ty.width == 0 || ty.height == 0 {
            return Err(Error::Image);
        }
        prev = Some(n);
    }
    Err(Error::Program)
}

// The input to this step is already verified and use-def order is linear.
fn lower(ctx: &Context, root: Node) -> Result<Schedule, Error> {
    let ops = nodes(ctx, root);
    let [_, body @ .., _] = ops.as_slice() else {
        return Err(Error::Program);
    };
    if let [n] = body
        && is::<Direct>(ctx, *n)
    {
        return Ok(Schedule::Direct);
    }
    let [decode, middle @ .., encode] = body else {
        return Err(Error::Program);
    };
    if !(is::<Decode>(ctx, *decode) || is::<DecodeEffects>(ctx, *decode))
        || !is::<DisplayMap>(ctx, *encode)
    {
        return Err(Error::Program);
    }
    Ok(Schedule::Staged(lower_stages(ctx, middle)?))
}

fn lower_stages(ctx: &Context, middle: &[Node]) -> Result<Vec<Stage>, Error> {
    let mut stages = Vec::new();
    for &n in middle {
        let target = image(ctx, n)?;
        let dst = [target.width, target.height];
        if is::<Transform>(ctx, n) {
            stages.push(Stage::Transform(dst));
        } else if is::<Peak>(ctx, n) {
            stages.push(Stage::MeasurePeak(dst));
        } else if is::<Ewa>(ctx, n) {
            stages.push(Stage::Ewa(dst));
        } else if is::<Resize>(ctx, n) {
            let source = image(ctx, input(ctx, n).defining_op().ok_or(Error::Program)?)?;
            let mut size = [source.width, source.height];

            // Preserve horizontal-first rounding except when shrinking height
            // before expanding width avoids a larger intermediate.
            let order = if dst[1] < size[1] && dst[0] > size[0] {
                [1, 0]
            } else {
                [0, 1]
            };
            for axis in order {
                if size[axis] != dst[axis] {
                    size[axis] = dst[axis];
                    stages.push(if axis == 0 {
                        Stage::Horizontal(size)
                    } else {
                        Stage::Vertical(size)
                    });
                }
            }
        } else {
            return Err(Error::Program);
        }
    }
    Ok(stages)
}

pub(super) fn compile(
    program: Program,
    mut emit: impl FnMut(&dyn std::fmt::Display),
) -> Result<Schedule, Error> {
    let ctx = &mut Context::new();
    let root = optimize(ctx, program, None, &mut emit)?;
    lower(ctx, root)
}

fn optimize(
    ctx: &mut Context,
    program: Program,
    screen: Option<Viewport>,
    mut emit: impl FnMut(&dyn std::fmt::Display),
) -> Result<Node, Error> {
    let root = build(ctx, program, screen);
    verify(ctx, root)?;
    emit(&root.disp(ctx));
    let mut passes = Passes::default();
    passes.add_pass(Rewrite::Identity);
    passes.add_pass(Rewrite::Fuse);
    passes
        .run(root, ctx, &mut AnalysisManager::default())
        .map_err(compiler)?;
    verify(ctx, root)?;
    emit(&root.disp(ctx));
    Ok(root)
}

// Lower the display tail to one fragment shader. The linear frame before
// video.display stays resident across refreshes, overlay changes and pauses.
pub(super) fn playback(
    mut program: Program,
    screen: Viewport,
    emit: impl FnMut(&dyn std::fmt::Display),
) -> Result<PlaybackSchedule, Error> {
    program.target = screen.video_size(program.transform.unwrap_or(program.source))?;
    let ctx = &mut Context::new();
    let root = optimize(ctx, program, Some(screen), emit)?;
    let ops = nodes(ctx, root);
    let [_, decode, rest @ .., sink] = ops.as_slice() else {
        return Err(Error::Program);
    };
    if !is::<Present>(ctx, *sink)
        || !(is::<Decode>(ctx, *decode) || is::<DecodeEffects>(ctx, *decode))
    {
        return Err(Error::Program);
    }
    let mut tail = rest.iter().rev().copied().peekable();
    let dither = tail.next_if(|&n| is::<Dither>(ctx, n)).is_some();
    tail.next_if(|&n| is::<Encode>(ctx, n) || is::<EncodeEffects>(ctx, n))
        .ok_or(Error::Program)?;
    let overlay = tail.next_if(|&n| is::<Overlay>(ctx, n)).is_some();
    let place = tail
        .next_if(|&n| is::<Place>(ctx, n))
        .ok_or(Error::Program)?;
    let tone = tail
        .next_if(|&n| is::<Tone>(ctx, n))
        .ok_or(Error::Program)?;
    let size = image(ctx, tone)?;
    let window = image(ctx, place)?;
    let canvas = [window.width, window.height];
    let video_size = [size.width, size.height];
    let offset = std::array::from_fn(|i| (canvas[i] as i32 - video_size[i] as i32) / 2);
    let stages = lower_stages(
        ctx,
        &rest[..rest.iter().position(|&n| n == tone).ok_or(Error::Program)?],
    )?;
    Ok(PlaybackSchedule {
        sample_planes: is::<Decode>(ctx, *decode),
        stages,
        canvas,
        video_size,
        offset,
        overlay,
        dither,
    })
}

use nocebo_tensor::{DType, Layout, TensorType};
use pliron::identifier::Identifier;

#[pliron_type(
    name = "tensor.ranked",
    format = "`<` $dtype `,` $layout `,` `[` vec($shape, CharSpace(`,`)) `]` `>`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct Ranked {
    dtype: Identifier,
    layout: Identifier,
    shape: Vec<u32>,
}
fn ranked(ctx: &mut Context, t: &TensorType) -> Result<TypeHandle, Error> {
    let element = match t.dtype() {
        DType::U8 => ident!("u8"),
        DType::I8 => ident!("i8"),
        DType::F16 => ident!("f16"),
        DType::I32 => ident!("i32"),
        DType::F32 => ident!("f32"),
        DType::BF16 => ident!("bf16"),
        dt => Identifier::try_from(format!(
            "code{}_b{}_x{}",
            dt.code().0,
            dt.bits(),
            dt.lanes()
        ))
        .map_err(compiler)?,
    };
    let axes = match t.layout() {
        Layout::LINEAR => ident!("linear"),
        Layout::NCHW => ident!("nchw"),
        Layout::NHWC => ident!("nhwc"),
        Layout(id) => Identifier::try_from(format!("layout{id}")).map_err(compiler)?,
    };
    Ok(Ranked::get(ctx, element, axes, t.shape().to_vec()).into())
}
define!(ToTensor, "video.to_tensor", 1, 1);
define!(FromTensor, "video.from_tensor", 1, 1);

#[pliron_op(name="tensor.convolution",format,interfaces=[NResultsInterface<1>],verifier="succ")]
struct Convolution;
#[pliron_op(name="tensor.pixel_shuffle",format,interfaces=[NResultsInterface<1>],verifier="succ")]
struct PixelShuffle;

define!(NextFrame, "temporal.next", 1, 1);
define!(LinearSample, "video.linear_sample", 1, 1);
define!(Deadline, "temporal.on_deadline", 2, 1);

// Propagate frame offsets through SSA. A deadline joins the fast and slow
// paths for one PTS, consuming their retained images at display time.
fn temporal(ctx: &Context, ops: &[Node]) -> Result<Option<crate::TemporalPlan>, Error> {
    let mut offsets = std::collections::HashMap::new();
    let mut plan = None;
    for &op in ops {
        if is::<Input>(ctx, op) {
            offsets.insert(result(ctx, op), 0usize);
            continue;
        }
        let first = input(ctx, op);
        let mut offset = *offsets.get(&first).ok_or(Error::Program)?;
        if op
            .deref(ctx)
            .operands()
            .any(|v| offsets.get(&v) != Some(&offset))
        {
            return Err(Error::Program);
        }
        if is::<Output>(ctx, op) {
            if offset != 0 {
                return Err(Error::Program);
            }
            continue;
        }
        let out = result(ctx, op);
        if is::<NextFrame>(ctx, op) {
            if first.get_type(ctx) != out.get_type(ctx) {
                return Err(Error::Program);
            }
            offset += 1;
        } else if is::<Deadline>(ctx, op) {
            if plan.is_some()
                || offset == 0
                || op
                    .deref(ctx)
                    .operands()
                    .any(|v| v.get_type(ctx) != out.get_type(ctx))
            {
                return Err(Error::Program);
            }
            plan = Some(crate::TemporalPlan { lookahead: offset });
            offset = 0;
        }
        offsets.insert(out, offset);
    }
    Ok(plan)
}

pub(super) fn network(
    size: Size,
    layers: &[crate::Layer],
    lookahead: usize,
    mut emit: impl FnMut(&dyn std::fmt::Display),
) -> Result<crate::Network, Error> {
    use std::collections::HashMap;
    if size.contains(&0) || size.iter().any(|&v| v > u32::MAX / 2) {
        return Err(Error::Image);
    }
    let doubled = size.map(|v| v * 2);
    let ctx = &mut Context::new();
    let module = ModuleOp::new(ctx, ident!("cnn"));
    let src_ty = ty(ctx, size, ENCODED);
    let src = Operation::new(
        ctx,
        Input::get_concrete_op_info(),
        vec![src_ty],
        vec![],
        vec![],
        0,
    );
    module.append_operation(ctx, src, 0);
    let mut src = src;
    for _ in 0..lookahead {
        let next = Operation::new(
            ctx,
            NextFrame::get_concrete_op_info(),
            vec![src_ty],
            vec![result(ctx, src)],
            vec![],
            0,
        );
        module.append_operation(ctx, next, 0);
        src = next;
    }
    let tensor = |[w, h]: Size, dtype| TensorType::new(&[1, h, w, 4], dtype, Layout::NHWC);
    let input_type = tensor(size, DType::U8)?;
    let output_type = tensor(doubled, DType::U8)?;
    let feature_type = tensor(size, DType::F16)?;
    let src_tensor = ranked(ctx, &input_type)?;
    let feature = ranked(ctx, &feature_type)?;
    let dst_tensor = ranked(ctx, &output_type)?;
    let convert = Operation::new(
        ctx,
        ToTensor::get_concrete_op_info(),
        vec![src_tensor],
        vec![result(ctx, src)],
        vec![],
        0,
    );
    module.append_operation(ctx, convert, 0);
    let mut names = HashMap::from([(0, result(ctx, convert))]);
    if layers.len() < 2 {
        return Err(Error::Program);
    }
    for (i, layer) in layers.iter().enumerate() {
        let last = i + 1 == layers.len();
        if layer.inputs.is_empty()
            || (last && layer.inputs.iter().skip(1).any(|id| *id == 0))
            || (layer.output == 0) != last
            || (last && (layer.inputs[0] != 0 || !matches!(layer.inputs.len(), 2 | 4)))
        {
            return Err(Error::Program);
        }
        let operands = layer
            .inputs
            .iter()
            .map(|n| names.get(n).copied().ok_or(Error::Program))
            .collect::<Result<Vec<_>, _>>()?;
        let (kind, t) = if last {
            (PixelShuffle::get_concrete_op_info(), dst_tensor)
        } else {
            (Convolution::get_concrete_op_info(), feature)
        };
        let op = Operation::new(ctx, kind, vec![t], operands, vec![], 0);
        module.append_operation(ctx, op, 0);
        names.insert(layer.output, result(ctx, op));
    }
    let out_ty = ty(ctx, doubled, ENCODED);
    let encoded = Operation::new(
        ctx,
        FromTensor::get_concrete_op_info(),
        vec![out_ty],
        vec![names[&0]],
        vec![],
        0,
    );
    module.append_operation(ctx, encoded, 0);
    let encoded = if lookahead > 0 {
        // The display sampler implements this branch lazily, without allocating
        // a second full-resolution output for the fallback.
        let fast = Operation::new(
            ctx,
            LinearSample::get_concrete_op_info(),
            vec![out_ty],
            vec![result(ctx, src)],
            vec![],
            0,
        );
        module.append_operation(ctx, fast, 0);
        let select = Operation::new(
            ctx,
            Deadline::get_concrete_op_info(),
            vec![out_ty],
            vec![result(ctx, encoded), result(ctx, fast)],
            vec![],
            0,
        );
        module.append_operation(ctx, select, 0);
        select
    } else {
        encoded
    };
    let sink = Operation::new(
        ctx,
        Output::get_concrete_op_info(),
        vec![],
        vec![result(ctx, encoded)],
        vec![],
        0,
    );
    module.append_operation(ctx, sink, 0);
    let root = module.get_operation();
    verify_operation(root, ctx).map_err(compiler)?;
    emit(&root.disp(ctx));

    // Convert SSA uses to live intervals. An operand cannot alias the storage
    // image of its last reader, even when the source name is overwritten.
    let ops = nodes(ctx, root);
    let mut last_use = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        for value in op.deref(ctx).operands() {
            last_use.insert(value, i);
        }
    }
    let mut slots = HashMap::from([(result(ctx, convert), 0)]);
    let mut features = Vec::new();
    let mut until = Vec::new();
    let mut physical = Vec::new();
    for (i, &op) in ops
        .iter()
        .enumerate()
        .filter(|(_, op)| is::<Convolution>(ctx, **op) || is::<PixelShuffle>(ctx, **op))
    {
        let inputs = op.deref(ctx).operands().map(|v| slots[&v]).collect();
        let value = result(ctx, op);
        let end = *last_use.get(&value).ok_or(Error::Program)?;
        let output = if is::<PixelShuffle>(ctx, op) {
            0
        } else {
            if value.get_type(ctx) != feature {
                return Err(Error::Program);
            }
            let id = until
                .iter()
                .enumerate()
                .position(|(j, &n)| n < i && features[j] == feature_type)
                .unwrap_or(until.len());
            if id == until.len() {
                features.push(feature_type.clone());
                until.push(end);
            } else {
                until[id] = end;
            }
            id + 1
        };
        slots.insert(value, output);
        physical.push(crate::Layer { inputs, output });
    }
    Ok(crate::Network {
        temporal: temporal(ctx, &ops)?,
        size,
        doubled,
        temporaries: until.len(),
        input: input_type,
        output: output_type,
        features,
        layers: physical,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deadline_requires_matching_frame_and_image_type() {
        let ctx = &mut Context::new();
        let t = ty(ctx, [8, 8], ENCODED);
        let other = ty(ctx, [16, 16], ENCODED);
        let src = Operation::new(
            ctx,
            Input::get_concrete_op_info(),
            vec![t],
            vec![],
            vec![],
            0,
        );
        let next = Operation::new(
            ctx,
            NextFrame::get_concrete_op_info(),
            vec![t],
            vec![result(ctx, src)],
            vec![],
            0,
        );
        for (fallback, output) in [(src, t), (next, other)] {
            let select = Operation::new(
                ctx,
                Deadline::get_concrete_op_info(),
                vec![output],
                vec![result(ctx, next), result(ctx, fallback)],
                vec![],
                0,
            );
            assert!(matches!(
                temporal(ctx, &[src, next, select]),
                Err(Error::Program)
            ));
        }
    }
    #[test]
    fn custom_type_metadata_survives_interning() {
        let ctx = &mut Context::new();
        let mut ids = std::collections::HashSet::new();
        for (code, width, lanes, layout) in [
            (201, 16, 1, 77),
            (202, 16, 1, 77),
            (201, 8, 2, 77),
            (201, 16, 2, 77),
            (201, 16, 1, 78),
        ] {
            let dt = DType::new(nocebo_tensor::DTypeCode(code), width, lanes).unwrap();
            let ty = TensorType::new(&[1, 3, 4, 5], dt, Layout(layout)).unwrap();
            assert!(ids.insert(ranked(ctx, &ty).unwrap()));
        }
    }

    #[test]
    fn reject_encoded_sent_to_linear_scaler() {
        let ctx = &mut Context::new();
        let root = build(ctx, Program::new([32, 32], [16, 16]), None);
        let ops = nodes(ctx, root);
        result(ctx, ops[1]).replace_all_uses_with(ctx, &result(ctx, ops[0]));
        Operation::erase(ops[1], ctx);
        verify_operation(root, ctx).unwrap();
        assert!(matches!(verify(ctx, root), Err(Error::Image)));
    }
    #[test]
    fn fusion_respects_shared_tone_result() {
        let ctx = &mut Context::new();
        let root = build(ctx, Program::new([32, 32], [16, 16]), None);
        let ops = nodes(ctx, root);
        let t = result(ctx, ops[4]).get_type(ctx);
        let other = Operation::new(
            ctx,
            Encode::get_concrete_op_info(),
            vec![t],
            vec![result(ctx, ops[3])],
            vec![],
            0,
        );
        other.insert_before(ctx, ops[5]);
        let status = Rewrite::Fuse
            .run(root, ctx, &mut AnalysisManager::default())
            .unwrap();
        assert_eq!(status.ir_changed, IRStatus::Unchanged);
        verify_operation(root, ctx).unwrap();
    }
}
