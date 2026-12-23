//! Host-side polynomial compiler for normalized, caller-supplied HDR curves.
use crate::{Error, Plan, color::Primaries};

#[derive(Debug, Clone)]
pub struct Metadata {
    pub channels: [Vec<Segment>; 3],
    pub nonlinear: [[f32; 3]; 3],
    pub offset: [f32; 3],
    pub linear: [[f32; 3]; 3],
    pub nlq: Option<[Nlq; 3]>,
}
#[derive(Clone, Copy, Debug)]
pub struct Nlq {
    pub offset: f32,
    pub maximum: f32,
    pub threshold: f32,
    pub slope: f32,
}
#[derive(Clone, Debug)]
pub struct Segment {
    pub curve: Curve,
    pub start: f32,
}
#[derive(Clone, Debug)]
pub enum Curve {
    Polynomial([f32; 3]),
    Mmr {
        constant: f32,
        orders: Vec<[f32; 7]>,
    },
}

impl Segment {
    // Store each of the seven terms as a Horner triple, so the GPU can
    // evaluate a polynomial or MMR with the same branch-free operation.
    fn record(&self, axis: usize) -> Result<[f32; 23], Error> {
        let mut block = [0.; 23];
        block[0] = self.start;
        match &self.curve {
            Curve::Polynomial([bias, scale, square]) => {
                block[1] = *bias;
                block[2 + 3 * axis] = *scale;
                block[3 + 3 * axis] = *square;
            }
            Curve::Mmr { constant, orders } => {
                if orders.is_empty() || orders.len() > 3 {
                    return Err(Error::DolbyVision);
                }
                block[1] = *constant;
                for (degree, terms) in orders.iter().enumerate() {
                    for (variable, &value) in terms.iter().enumerate() {
                        block[2 + 3 * variable + degree] = value;
                    }
                }
            }
        }
        Ok(block)
    }
}

impl Metadata {
    pub(crate) fn pack(&self) -> Result<Vec<f32>, Error> {
        // Three affine rows, three post-PQ rows, four residual parameters per
        // channel, then component counts and eight records per channel.
        let mut out = Vec::new();
        for row in self.nonlinear {
            out.extend(row);
            out.push(
                -row.into_iter()
                    .zip(self.offset)
                    .map(|(x, y)| x * y)
                    .sum::<f32>(),
            );
        }
        for row in Primaries::Bt2020.lms_to_rgb() {
            for i in [0, 1, 2] {
                out.push((0..3).map(|j| row[j] * self.linear[j][i]).sum());
            }
        }
        if let Some(params) = self.nlq {
            for n in params {
                if n.maximum < 0. || n.threshold < 0. || n.slope < 0. {
                    return Err(Error::DolbyVision);
                }
                out.extend([n.offset, n.maximum, n.slope, n.threshold]);
            }
        } else {
            out.resize(33, 0.);
        }
        for (axis, parts) in self.channels.iter().enumerate() {
            if parts.len() > 8 {
                return Err(Error::DolbyVision);
            }
            out.push(parts.len() as f32);
            let end = out.len() + 8 * 23;
            let mut lower = -1.;
            for part in parts {
                if !(0.0..=1.0).contains(&part.start) || part.start <= lower {
                    return Err(Error::DolbyVision);
                }
                lower = part.start;
                out.extend(part.record(axis)?);
            }
            out.resize(end, 0.);
        }
        if out.iter().all(|x| x.is_finite()) {
            Ok(out)
        } else {
            Err(Error::DolbyVision)
        }
    }
}
impl Plan {
    /// Replace the mapping and optional full-resolution YUV enhancement codes.
    pub fn set_dovi(
        &mut self,
        m: &Metadata,
        enhancement: Option<&[[f32; 3]]>,
    ) -> Result<(), Error> {
        let Some((rules, residual)) = &self.dovi else {
            return Err(Error::DolbyVision);
        };
        let packed = m.pack()?;
        match (m.nlq, enhancement) {
            (None, None) => {}
            (Some(_), Some(img)) => {
                let bytes = bytemuck::cast_slice(img);
                if bytes.len() as u64 != residual.size()
                    || !img.as_flattened().iter().all(|v| v.is_finite())
                {
                    return Err(Error::Layout);
                }
                self.queue.write_buffer(residual, 0, bytes);
            }
            _ => return Err(Error::DolbyVision),
        }
        self.queue
            .write_buffer(rules, 0, bytemuck::cast_slice(&packed));
        self.needs_el = false;
        Ok(())
    }
}
