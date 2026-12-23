//! Same fixed linear pipeline with the SSA edges implicit in instruction order.
use crate::{Error, Recipe, Size};
#[derive(Clone, Copy)]
enum Op {
    P010(Size),
    DecodePq,
    Lanczos3(Size),
    Reinhard,
    Srgb,
    Output,
    Direct,
    DisplayMap,
}
use Op::*;

fn verify(ops: &[Op]) -> Result<(), Error> {
    let valid = |[w, h]: Size| w > 0 && h > 0;
    let Some((&P010(src), rest)) = ops.split_first() else {
        return Err(Error::Program);
    };
    if !valid(src) {
        return Err(Error::Image);
    }
    match rest {
        [DecodePq, Lanczos3(dst), Reinhard, Srgb, Output]
        | [DecodePq, Lanczos3(dst), DisplayMap, Output] => {
            if valid(*dst) {
                Ok(())
            } else {
                Err(Error::Image)
            }
        }
        [DecodePq, Reinhard, Srgb, Output] | [Direct, Output] => Ok(()),
        _ => Err(Error::Program),
    }
}

fn optimize(ops: &mut Vec<Op>) {
    if let [P010(src), DecodePq, Lanczos3(dst), ..] = ops.as_slice()
        && src == dst
    {
        ops.remove(2);
    }
    match ops.as_slice() {
        [P010(_), DecodePq, Reinhard, Srgb, Output] => {
            ops.splice(1..4, [Direct]);
        }
        [P010(_), DecodePq, Lanczos3(_), Reinhard, Srgb, Output] => {
            ops.splice(3..5, [DisplayMap]);
        }
        _ => {}
    }
}

pub fn compile(src: Size, dst: Size) -> Result<Recipe, Error> {
    let mut ops = vec![P010(src), DecodePq, Lanczos3(dst), Reinhard, Srgb, Output];
    verify(&ops)?;
    optimize(&mut ops);
    verify(&ops)?;
    match *ops.as_slice() {
        [P010(src), Direct, Output] => Ok(Recipe::Direct(src)),
        [P010(src), DecodePq, Lanczos3(dst), DisplayMap, Output] => Ok(Recipe::Scale(src, dst)),
        _ => Err(Error::Program),
    }
}
