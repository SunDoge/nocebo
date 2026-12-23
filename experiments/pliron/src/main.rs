use nocebo_ir::{Program, Schedule, Stage};
mod plain;
use snafu::Snafu;

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(display("invalid image dimensions or color domain"))]
    Image,
    #[snafu(display("unsupported video program"))]
    Program,
}
type Size = [u32; 2];
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Recipe {
    Direct(Size),
    Scale(Size, Size),
}

use nocebo::{Filter, Format, Plan, Renderer, Settings, color::*};
use std::{hint::black_box, time::Instant};

fn plan(gpu: &Renderer, recipe: Recipe) -> Result<Plan, nocebo::Error> {
    let (src, dst, filter) = match recipe {
        Recipe::Direct(s) => (s, s, Filter::Nearest),
        Recipe::Scale(s, d) => (s, d, Filter::Lanczos3),
    };
    gpu.plan(
        src,
        dst,
        Settings {
            format: Format::P010,
            yuv: Yuv {
                matrix: Matrix::Bt2020,
                ..Default::default()
            },
            source: ColorSpace {
                transfer: Transfer::Pq,
                peak: 1000.,
                primaries: Primaries::Bt2020,
            },
            tone_map: ToneMap::Reinhard,
            filter,
            ..Default::default()
        },
    )
}

fn median_ns<const N: usize, T>(mut f: impl FnMut() -> T) -> f64 {
    let mut times = [0.; 21];
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..N {
            black_box(f());
        }
        *t = start.elapsed().as_secs_f64() * 1e9 / N as f64;
    }
    times.sort_by(f64::total_cmp);
    times[10]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let src = [1920, 1080];
    let cpu_only = std::env::args().any(|a| a == "--cpu-only");
    let gpu = if cpu_only {
        None
    } else {
        Some(pollster::block_on(Renderer::new())?)
    };
    for dst in [src, [1280, 720]] {
        let recipe = plain::compile(src, dst)?;
        let plain =
            median_ns::<10000, _>(|| plain::compile(black_box(src), black_box(dst)).unwrap());
        println!("{recipe:?}: enum {plain:.1} ns");
        let program = Program::new(src, dst);
        let (optimized, before, after) = program.inspect()?;
        println!("Before:\n{before}After:\n{after}");
        let expected = match recipe {
            Recipe::Direct(_) => Schedule::Direct,
            Recipe::Scale(s, d) => {
                Schedule::Staged(vec![Stage::Horizontal([d[0], s[1]]), Stage::Vertical(d)])
            }
        };
        assert_eq!(optimized, expected);
        let ir_ns = median_ns::<50, _>(|| black_box(program).compile().unwrap());
        println!("{optimized:?}: pliron {ir_ns:.1} ns");
        if let Some(gpu) = &gpu {
            let mut a = plan(gpu, recipe)?;
            // Check equivalent settings through a second public renderer call.
            let mut reference = Settings {
                format: Format::P010,
                tone_map: ToneMap::Reinhard,
                ..Default::default()
            };
            reference.yuv.matrix = Matrix::Bt2020;
            reference.source.primaries = Primaries::Bt2020;
            reference.source.peak = 1000.;
            reference.source.transfer = Transfer::Pq;
            let mut b = gpu.plan(src, dst, reference)?;
            let bytes = Format::P010.byte_len(src).unwrap();
            let frame: Vec<_> = (0..bytes / 2)
                .flat_map(|i| ((((i * 173 + i / 71) % 877 + 64) as u16) << 6).to_le_bytes())
                .collect();
            let actual = a.render(&frame)?;
            let expected = b.render(&frame)?;
            assert!(actual == expected, "GPU output mismatch");
            assert!(actual.as_chunks::<4>().0.windows(2).any(|w| w[0] != w[1]));
            let setup = median_ns::<1, _>(|| plan(gpu, recipe).unwrap());
            println!(
                "GPU bytes matched: {}, shared Plan setup + drop: {setup:.1} ns",
                actual.len()
            );
        }
    }
    Ok(())
}
