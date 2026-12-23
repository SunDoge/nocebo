# nocebo-ir

`Renderer::plan`、`plan_with` 和 `plan_with_hook` 在创建渲染计划时调用该 crate。它依赖 pliron 0.20.0 和 SNAFU，独立于 wgpu。每次构建使用局部 Context，返回普通 Rust 数据。多帧复用同一个 Plan 时不会重新编译 IR。

## 观察编译结果

```rust
use nocebo_ir::{Program, Schedule, Stage};

let p = Program::new([1920, 1080], [1280, 720]);
let (schedule, before, after) = p.inspect()?;
assert_eq!(schedule, Schedule::Staged(vec![
    Stage::Horizontal([1280, 1080]),
    Stage::Vertical([1280, 720]),
]));
println!("{before}\n{after}");
# Ok::<(), nocebo_ir::Error>(())
```

在仓库根目录运行 `cargo test --locked -p nocebo-ir` 验证调度。运行 `cargo run --locked --release --manifest-path experiments/pliron/Cargo.toml -- --cpu-only` 打印示例的原始和优化后 IR。

## 调度范围

- SSA 图像类型包含宽、高和处理域。文本中的 0 表示输入样本，1 表示线性光，2 表示已完成显示映射的颜色，3 表示编码输出。具体传递函数、色彩矩阵、滤波权重和资源绑定由渲染器提供。
- 验证器在重写前后检查单链拓扑、正尺寸和域转换。恒等缩放消除只匹配缩放节点。同尺寸的旋转、混合或峰值统计仍有可观察的效果。
- 优化器把显示映射和编码合并。解码与编码相邻、无需扩展效果且中间结果只有一个消费者时，可以选择直接转换内核。浮点输出、LUT、字幕、抖动、用户钩子等会阻止直接转换。
- 分阶段计划按 IR 顺序执行变换、峰值统计和缩放。可分离缩放跳过不变的轴，横向放大且纵向缩小时优先缩小。一个逻辑阶段可以对应多个 GPU 调度。去隔行、插帧和颗粒的内部计算由后端展开。

## 播放调度

`Program::playback` 以窗口尺寸、旋转后的像素宽高比和放置策略推导视频尺寸。窗口尺寸覆盖普通计划的 target。先在视频分辨率处理变换、峰值统计和缩放，缓存最后一张线性光纹理。随后将显示映射、`video.place`、可选的 `video.overlay_linear`、编码、可选的 `video.dither` 和 `video.present` 降低为一次全屏三角形绘制。视频缓存与窗口像素空间分离，字幕变化无需重跑缩放。

```rust
use nocebo_ir::{Fit, Program, Viewport};
let program = Program::new([720, 576], [1920, 1080]);
let (screen, dumps) = program.inspect_playback(Viewport {
    size: [1920, 1080], pixel_aspect: [16, 15],
    fit: Fit::Contain, overlay: true, dither: true,
})?;
assert_eq!(screen.video_size, [1440, 1080]);
assert_eq!(screen.offset, [240, 0]);
assert!(dumps[1].contains("video.present"));
# Ok::<(), nocebo_ir::Error>(())
```

## 模型接入设计草案

当前没有模型加载器或推理内核。建议先把模型视为具有明确输入和输出的图像操作，内部多层计算由专用后端展开。首个原型可以使用固定 2 倍超分模型。

1. 声明模型接受的传递函数、原色、数值范围、通道顺序、alpha 表示和精度。只在能满足输入要求时插入节点。不能假定所有模型都接受线性 HDR 或预乘 alpha。
2. 由模型输入推导输出尺寸，检查尺寸溢出、设备限制和临时内存。1280×720 经 2 倍超分得到 2560×1440。目标为 1920×1080 时再缩小，目标为 2560×1440 时可消除后续缩放。保留原始字幕和 UI 分辨率，在视频增强完成后合成。
3. 模型默认阻止前后算子跨越它合并或重排。在同一 wgpu 设备上保持纹理驻留，权重和计算管线按模型版本、设备和精度复用。用独立参考结果检查颜色、边缘、奇数尺寸和分块接缝。
4. 若需要优化模型内部的卷积、残差连接或跨帧状态，再增加特征图类型、多个输入、活跃区间分析与历史帧失效规则。目前的线性验证器和调度表尚不能表达这些依赖。

## 2× CNN 调度实验

`Network::compile` 单独编译卷积和像素重排子图。通过 `video.to_tensor` 和 `video.from_tensor` 标记图像与张量的边界。`tensor.ranked` 记录数据类型、轴顺序和静态维度。源图和结果是 NHWC U8，`tensor.convolution` 的特征图是 NHWC F16，`tensor.pixel_shuffle` 负责最终重排。模型层的输入编号按读取顺序解析，同一编号再次写入会定义新的 SSA 值。最后一层读取原图和一张或三张特征图，输出双倍宽高的图像。编译器按 SSA 最后一次读取的位置复用类型相同的特征纹理，正在读取的输入不会与当前层的输出共用纹理。层内的权重和 WGSL 由调用者提供，暂不跨层融合。

```rust
use nocebo_ir::{Layer, Network};

let layers = [
    Layer { inputs: vec![0], output: 1 },
    Layer { inputs: vec![1], output: 2 },
    Layer { inputs: vec![2], output: 3 },
    Layer { inputs: vec![0, 3], output: 0 },
];
let plan = Network::inspect([640, 360], &layers, |ir| println!("{ir}"))?;
assert_eq!(plan.temporaries, 2);
assert_eq!(plan.doubled, [1280, 720]);
# Ok::<(), nocebo_ir::Error>(())
```

## 流式 CNN 调度

`Network::streaming` 为单帧超分模型构造跨帧执行计划。通过 `temporal.next` 引用下一帧，原始分支通过 `video.linear_sample` 匹配增强分支的逻辑输出尺寸。`temporal.on_deadline` 接受两个 SSA 操作数。编译器沿数据依赖传播帧偏移，检查两路来自相同时间点且类型一致，显示端的偏移必须归零。后端把线性采样合并到最终显示，省去单独的回退输出纹理。

```rust
use nocebo_ir::{Layer, Network};
let layers = [
    Layer { inputs: vec![0], output: 1 },
    Layer { inputs: vec![0, 1], output: 0 },
];
let network = Network::streaming([1920, 1080], &layers, |ir| println!("{ir}"))?;
let plan = network.temporal.unwrap();
assert_eq!((plan.lookahead(), plan.slots()), (1, 2));
# Ok::<(), nocebo_ir::Error>(())
```

`Network::buffered(size, layers, depth, emit)` 将 1 至 7 个 `temporal.next` 连接起来，编译器据此规划当前帧和未来 depth 帧的槽位。`Network::streaming` 等价于深度 1。`Network::compile` 保留逐帧执行方式。当前流式计划只调度单帧 CNN，尚未实现多帧模型输入或插帧。
