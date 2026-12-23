# nocebo

nocebo 是基于 Rust、wgpu 和 WGSL 的视频处理库。它可以在 GPU 上完成颜色转换、HDR 色调映射、缩放、插帧和图层合成。处理结果可以直接交给下一个 GPU 任务、呈现到窗口表面，或读回为紧密排列的像素。命令行工具支持图片和原始视频流。

## 构建与试跑

使用较新的 Rust stable 和支持计算着色器的 wgpu 设备。Linux 无显示器环境可以使用 Mesa Lavapipe。

```sh
cargo build --release --locked --workspace
target/release/nocebo-cli image input.jpg output.png 1920x1080 ewa-lanczos --rotate 90
target/release/nocebo-cli raw nv12 1920x1080 1280x720 spline36 < input.nv12 > output.rgba
target/release/nocebo-cli raw p010 3840x2160 1920x1080 --tone-map bt2390 --detect-peak < input.p010 > output.rgba
target/release/nocebo-cli raw --help
```

命令由 usage-rs 7.7.0 定义。SNAFU 0.9.2 负责库和 CLI 的错误报告。命令失败返回非零状态，原始帧输出写入 stdout，诊断写入 stderr。

- `image INPUT OUTPUT WIDTHxHEIGHT [FILTER]` 读 PNG/JPEG，转成 8 位 sRGB 输入，输出 PNG。忽略内嵌 ICC。默认按指定宽高拉伸。
- `raw FORMAT SOURCE TARGET [FILTER]` 从标准输入连续读取紧密排列的帧，末帧不完整会报错。默认输出直通 alpha 的 sRGB RGBA8。指定 `--float-output` 改为小端 RGBA16Float，每像素 8 字节，传递函数不变。
- 输入可选 rgba、bgra、rgba16f、nv12、i420、i422、i444、i010、i210、i410、p010。I 系列平面顺序 Y/U/V，NV12、P010 为 Y/UV。色度宽高按各自采样率向上取整。10 位数据存入小端 16 位字，P010 高位对齐，其余低位对齐。
- CLI 假定 RGB 输入为 sRGB。YUV 默认为有限范围 BT.709、BT.1886，P010 默认为有限范围 BT.2020、PQ、1000 nit、Reinhard，8 位输出开启 Bayer 抖动。默认色度居中，SDR 峰值 203 nit。可用 `--full-range`、`--peak`、`--tone-map` 覆盖部分假设。原始字节不携带这些元数据。
- 公共参数包括 `--deband`、`--rotate`、`--lut file.cube`、`--icc display.icc` 和 `--hook file.wgsl`。LUT 与 ICC 二选一。ICC 目标变换输出相应设备的编码值，PNG 写出时不会自动嵌入目标配置文件。

## 视频播放

### 播放本地视频

[FFmpeg 播放示例](examples/ffmpeg/src/main.rs)使用独立的 Cargo workspace 和锁文件。[nocebo-ffmpeg 适配层](crates/nocebo-ffmpeg/README.md)和示例通过 ffmpeg-next 动态链接系统 FFmpeg，主工作区构建和测试无需安装 FFmpeg、winit 或 CPAL。

在 Debian 上可用以下命令安装示例的构建依赖并播放文件。已在 FFmpeg 7.1 上验证。

```sh
sudo apt install pkg-config libclang-dev libvulkan-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev libasound2-dev
cargo run --release --locked --manifest-path examples/ffmpeg/Cargo.toml -- /path/to/movie.mp4
```

按空格暂停或继续，Esc 退出，播放结束自动关闭。在文件名前加 `--mute` 跳过音频解码。音频设备无法打开时自动静音。

默认使用 FFmpeg 软件解码。Linux 下可用 `--hwaccel` 显式选择硬解，失败时直接报错。共享纹理路径支持 NV12 和 P010，不将解码帧下载到 CPU。启动日志列出解码后端、渲染适配器和像素格式。

| 参数 | 解码和渲染之间的数据传递 |
| --- | --- |
| `vulkan` | FFmpeg Vulkan Video 和 wgpu 共用 VkDevice，通过时间线信号量同步。nocebo 直接采样同一张多平面纹理。支持 H.264、H.265 和 AV1，需要驱动提供对应的 Vulkan Video 扩展、独立计算与解码队列及 NV12/P010 纹理支持。已在 RTX 5080 上验证。 |
| `dmabuf` | VA-API 直接导出 DRM PRIME，wgpu 按修饰符、偏移和行跨度导入 Y 和 UV 两个平面。要求驱动支持分层导出及外部内存导入。已在 Intel Arrow Lake 集显上验证。 |
| `cuda`、`vaapi` | CUDA 或 VA-API 硬解后下载至主存，再上传到 wgpu，供兼容性和性能对照使用。 |

```sh
cd examples/ffmpeg
cargo run --release --locked -- --hwaccel vulkan movie.mp4
cargo run --release --locked -- --hwaccel dmabuf movie.mp4
```

Linux 桌面同时提供 Wayland 和 X11 时，`--hwaccel vulkan` 使用 XWayland 窗口，兼容独显无法向原生 Wayland 窗口呈现的双 GPU 配置。仅提供 Wayland 时仍使用原生窗口。AV1 硬解要求系统 FFmpeg 包含原生 `av1` 解码器。

示例按时间戳调度音视频，落后时跳过过期画面。软件解码时常见 8/10 位 YUV 帧按行去除填充后上传，其他像素格式通过 libswscale 转为 RGBA8。nocebo 负责等比例缩放、颜色处理和窗口呈现。PQ 和 HLG 输入按 MaxCLL、母版峰值、默认 1000 nit 的顺序选择源峰值，映射至 SDR。音频由 libswresample 重采样后交给 CPAL。暂未实现跳转和字幕。

### Anime4K 超分辨率实验

[模型加载、同帧对比与双 GPU 实测](examples/ffmpeg/ANIME4K.md)。在 FFmpeg 示例中指定 `--anime4k s`、`m` 或 `l` 和 `--model /path/to/out/anime4k.rs` 可加载外部转换产物。按空格暂停，按 A 比较原图和 2× CNN 输出。

### 播放性能与画面校验

[双 GPU 测试结果与复现步骤](examples/ffmpeg/BENCHMARK.md)记录了两种输入的五轮数据。以下命令均在 `examples/ffmpeg` 下执行。`--benchmark` 关闭音频和播放节拍，依次解码所有视频帧并渲染至 960×540 BGRA8 sRGB 离屏纹理，每 8 帧和结尾等待 GPU 完成。用 `--double` 改为双倍源尺寸，`--frames N` 限制测试帧数。计时包含解码器和播放管线初始化，不含打开文件、创建 wgpu 设备和窗口呈现。双 GPU 主机可用 `VK_DRIVER_FILES` 固定 Vulkan 驱动，对照时应确认日志中的渲染设备相同。

```sh
cargo build --release --locked
target/release/nocebo-ffmpeg --benchmark --hwaccel vulkan movie.mp4
target/release/nocebo-ffmpeg --benchmark --hwaccel dmabuf movie.mp4
```

像素测试读取前 6 帧的渲染结果，逐帧比较时间戳及软件解码与共享纹理路径的输出。可将 `vulkan` 换为 `dmabuf`。播放和性能测试都不需要回读画面。

```sh
NOCEBO_TEST_FILE=movie.mp4 NOCEBO_TEST_DIRECT=vulkan cargo test --release --locked compare_decoder_surfaces -- --ignored --nocapture
```

播放无需 `ffmpeg` 命令行程序。以下无窗口解码测试会调用带 libx264 和 AAC 编码器的 `ffmpeg` 生成临时 MP4，检查 B 帧输出顺序、尾帧和音频重采样。设置环境变量 `NOCEBO_TEST_HWACCEL=cuda` 或 `NOCEBO_TEST_HWACCEL=vaapi` 可要求该测试走硬件解码。

```sh
cargo test --locked decode::tests -- --include-ignored
```

### 合成画面与窗口接入

运行[独立窗口示例](experiments/playback/src/main.rs)可查看 96 帧合成 NV12 画面、等比例缩放和窗口坐标下的进度条。示例使用独立 Cargo workspace，主库无需 winit。

```sh
cargo run --locked --manifest-path experiments/playback/Cargo.toml
```

在已有的 wgpu 窗口中，使用与解码器纹理及 Surface 兼容的设备。以下示例假定已配置 1920×1080 BGRA8 sRGB Surface，输入为有限范围 BT.709、BT.1886 的 1280×720 NV12 连续帧。

```rust
use nocebo::{Effects, Format, PlaybackTarget, PresentStatus, Renderer, Settings, color::Transfer, wgpu};

fn show(gpu: &Renderer, surface: &wgpu::Surface<'_>, frame: &[u8])
    -> Result<PresentStatus, nocebo::Error>
{
    let mut settings = Settings { format: Format::Nv12, ..Default::default() };
    settings.source.transfer = Transfer::Bt1886;
    let target = PlaybackTarget::new([1920, 1080], wgpu::TextureFormat::Bgra8UnormSrgb);
    let effects = Effects { overlay_size: Some(target.size), ..Default::default() };
    let mut player = gpu.playback([1280, 720], target, settings, effects)?;

    // 连续播放时只重复以下两步。窗口尺寸或格式变化时再重建计划。
    player.video().submit(frame)?;
    player.present(surface)
}
```

- 新帧用 `video().submit`、`submit_planes`、`submit_texture`、`submit_yuv_textures` 或 `submit_sample` 更新。播放计划的 `video().output()` 是线性光、预乘 alpha、以 nit 为单位的 RGBA16Float 缓存。调用 `draw` 或 `present` 才完成显示映射和输出编码。最终位深由目标附件格式决定。
- 使用外部渲染附件时，`submit_to` 和 `submit_yuv_to` 可将视频处理与绘制放入一次队列提交。暂停或重复显示时直接调用 `draw` 或 `present`，无需重新提交视频帧。播放路径的 `set_overlay` 接收窗口像素坐标下的直通 alpha sRGB RGBA8，允许覆盖黑边。字幕在线性光中合成，白点默认 203 nit，并受输出峰值限制。
- `PlaybackTarget::fit` 默认等比例完整显示。可选 `scene::Fit::Cover` 居中裁切、`Fill` 拉伸、`ScaleDown` 只缩小或 `Place` 按校正后的原尺寸放置。非方形像素用旋转前的 `pixel_aspect` 指定。Cover 先完整缩放再裁切，超出设备尺寸上限时返回错误。
- `PresentStatus::Skipped` 时保留缓存，等下次刷新重试。收到 `Reconfigure` 时重新配置 Surface，收到 `Lost` 时重建 Surface。窗口最小化到零尺寸时暂停提交。支持 RGBA8、BGRA8 及其 sRGB 变体、RGB10A2 和 RGBA16Float。sRGB 附件要求 sRGB 目标传递函数。HDR 的系统色彩空间和显示器配置由宿主负责。
- 同设备的 YUV 纹理在普通解码路径直接采样。去色带、胶片颗粒或 Dolby Vision 会使用原有的 GPU 打包路径。8 位纹理为 R8Unorm 和 Rg8Unorm，10 位纹理为 R16Uint 和 Rg16Uint。详见[纹理与窗口测试](crates/nocebo/tests/playback.rs)。宿主负责解码、资源同步、音视频时钟和刷新调度。

## Rust 调用

```rust
use nocebo::{Effects, Filter, Format, Renderer, Settings, color::Transfer};

async fn resize(frame: &[u8]) -> Result<Vec<u8>, nocebo::Error> {
    let gpu = Renderer::new().await?;
    let mut settings = Settings {
        format: Format::Nv12,
        filter: Filter::EwaLanczos,
        ..Default::default()
    };
    settings.source.transfer = Transfer::Bt1886;
    let mut plan = gpu.plan_with([1920, 1080], [1280, 720], settings, Effects::default())?;
    plan.render(frame)
}
```

连续处理应在循环外创建 Renderer 和 Plan。修改尺寸或固定参数时重建 Plan。已有设备可调用 `Renderer::from_device(device.clone(), queue.clone())`，设备需支持标准 WebGPU 限制，纹理、队列和表面须属于同一设备。

| 接口 | 用途 |
| --- | --- |
| `Plan::submit`、`submit_planes` | 上传连续字节，或按 Plane 的 stride、bottom_up 重排后上传 |
| `submit_texture` | 同设备 RGBA/BGRA/RGB10A2 采样纹理，使用 Rgba8 或 Rgba16Float 输入计划 |
| `submit_yuv_textures` | 传入独立的 Y、U、V 或 Y、UV 纹理。8 位用 R8Unorm/Rg8Unorm，10 位用 R16Uint/Rg16Uint |
| `output`、`download` | 获取当前输出纹理或同步读回。下一帧会覆盖输出，消费命令应先提交到同一队列 |
| `resubmit` | 对已上传的帧再次处理，可用于更新字幕后重绘 |
| `render_mapped` | 同步借用映射数据，回调收到缓冲区、行跨度和每行有效字节数，须跳过行尾填充 |
| `render`、`render_planes` | 提交并阻塞读回，适用于原生离线应用 |
| `Presenter::present` | 将编码纹理呈现到已配置的非 sRGB 表面，返回 true 时应重新配置表面 |
| `set_mix`、`submit_sample` | 线性光混合两帧。可配合 timeline::FrameQueue 按递增时间戳采样 |
| `flow` | 打开 motion_compensation 后，返回每个 8×8 块的双向位移纹理，RG 正向，BA 反向 |
| `set_color_controls` | 更新亮度、对比度、饱和度、色相、伽马和色温。播放时下次绘制生效，离屏计划调用 resubmit |
| `Playback::snapshot_rgba8` | 对 8 位 RGBA/BGRA 目标截图，包含黑边和字幕。返回紧密排列的 RGBA8 |
| `set_texture_neighbor`、`set_yuv_neighbor` | 保存前后帧的 GPU 快照，输入可为 RGBA、原生 NV12/P010 或独立 YUV 平面 |
| `set_neighbors` | YADIF/BWDIF 风格去隔行所需前后帧，流边界可重复当前帧。每次切换当前帧要同步更新 |
| `set_overlay` | 计划创建时预留 overlay_size。输入目标编码空间的直通 RGBA8 位图，可用于字幕 |
| `Renderer::compositor` | 在透明画布上按时间、z 顺序、矩形、适配方式和不透明度合成图层，返回 RGBA16Float |

同一计划的帧及其相邻帧共用颜色与颗粒参数。合成器要求图层有相同原色和传递函数。需要线性光合成时，各层先输出相同白点与峰值的线性 RGBA16Float，再用另一个 Plan 编码合成结果。

### 几何和调色

`Geometry::crop_f32` 使用旋转前的源像素坐标，格式为 `[x, y, width, height]`，与整数 `crop` 互斥。`zoom_pan(src, zoom, pan)` 在已有裁剪内缩放，倍率从 1 开始。平移范围是 −1 到 1，0 表示居中。着色器在重建场后进行亚像素采样，按旋转后的轴应用 `flip_x` 和 `flip_y`。

`Effects::controls` 默认全零。色相以度为单位，范围 ±180，其余参数范围 ±100。调色在显示线性 RGB 上执行，位于色调映射之后、字幕混合之前。色温是红蓝通道的相对增益。暂停时可用 `playback.video().set_color_controls(controls)?` 调色，无需重新上传帧。

设备启用 `wgpu::Features::PIPELINE_CACHE` 时，`Renderer::from_device` 创建空缓存。`Renderer::pipeline_cache` 返回句柄，宿主可通过 `get_data` 导出数据。只可使用来源可信且满足 wgpu 安全契约的数据恢复缓存，再通过 `Renderer::with_pipeline_cache` 传入。`Upscaler::for_renderer` 复用同一缓存。

### 颜色、HDR 和自定义处理

- BT.601/709/2020 矩阵、全范围和有限范围、Center/Left/TopLeft 色度位置。传递函数支持 Linear、sRGB、BT.1886、Gamma 2.2、PQ 和 HLG。原色支持 BT.709、BT.2020 和 Display P3。
- 缩放内部使用线性光、预乘 alpha 的 RGBA16Float 纹理。缩放包含最近邻、双线性、Mitchell、Catmull-Rom、Spline36、Lanczos3 和 EWA Lanczos。下采样放宽滤波核。
- 可选逐帧峰值检测、12 种色调映射、裁剪/去饱和/标记越界色、Bayer/蓝噪声/白噪声抖动。色调映射应用于最大 RGB 分量，检测峰值不做时间平滑。
- `color::lut::Lut::parse_cube` 支持三维 .cube 和 DOMAIN_MIN/MAX。ICC RGB 变换经 moxcms 采样成 3D LUT，WGSL 在目标编码空间做四面体插值。
- HDR10+ 需在 St2094_40 计划上调用 `set_hdr10_plus`，不传元数据时使用默认曲线。Dolby Vision 需 10 位 YUV、BT.2020、PQ 和已解码的 RPU 系数。支持分段多项式、MMR 与 LINEAR_DZ。FEL 需在 `set_dovi` 中提供已上采样的增强层三通道码值。
- `Effects::grain` 接收已解析的 AV1 或 H.274 频域模型参数。用 `set_grain` 更新种子。新参数表超过原容量时重建计划。胶片颗粒与去色带中的随机噪声相互独立。
- `plan_with_hook` 接受可信的 WGSL 函数，位置在 LUT 后、字幕与抖动前。只加载可信代码。示例：

```wgsl
fn hook(rgb: vec3f, pos: vec2u) -> vec3f {
    return vec3f(1.0) - rgb;
}
```

## Workspace

| Crate | 职责 |
| --- | --- |
| nocebo-color | 色彩元数据、D65 原色矩阵、HDR 标度、ICC 和 LUT |
| nocebo-filters | 可分离卷积权重、径向 Jinc 表、抖动矩阵 |
| nocebo-grain | 自回归和频域颗粒近似合成 |
| [nocebo-tensor](crates/nocebo-tensor/README.md) | 非泛型 Tensor、共享 Storage、外部内存释放器和可选的 wgpu 存储 |
| [nocebo-ir](crates/nocebo-ir/README.md) | pliron 视频方言、语义校验、恒等缩放消除、算子融合与调度 |
| [nocebo-runtime](crates/nocebo-runtime/README.md) | 流式 CNN 调度、GPU 完成通知、播放截止时间与过载退避 |
| nocebo-shaders | 编译期嵌入的 WGSL 程序 |
| nocebo | wgpu 资源与调度、帧队列、运动估计、合成及呈现 |
| nocebo-cli | 图片和视频流命令 |

## 验证

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

[渲染测试](crates/nocebo/tests/render.rs) 使用合成画面检查线性光缩放、透明边缘、行填充和单阶段转换的误差。[高级 GPU 测试](crates/nocebo/tests/advanced.rs) 覆盖分平面纹理、颗粒、场处理、插帧、合成及自定义 WGSL。色调映射测试对 12 条曲线分别输入 2、5 和 10 倍峰值比的 256 级灰阶，检查端点、单调性、中性色和透明度，并用解析公式核对 Clip、LinearLight 和 Reinhard。

### 可选字幕集成测试

字幕解析、字体选择和排版由播放器负责。播放器把生成的位图转换成直通 alpha 的 RGBA8，创建计划时预留 `Effects::overlay_size`，再用 `Plan::set_overlay` 更新或清空字幕。暂停时可以用 `Plan::resubmit` 重绘当前帧。

Linux 上的[字幕测试](crates/nocebo/tests/libass.rs)模拟播放器动态加载系统的 `libass.so.9`，需要可用的系统字体和 wgpu 设备。测试使用单色无描边字幕，验证显示时间、透明度和清除行为。常规构建、CLI 和默认测试无需安装 libass。

```sh
cargo test --locked -p nocebo --test libass -- --ignored
```

## 使用边界

- 宿主负责窗口创建、表面配置、视频解码和元数据解析。输入支持主机字节及同一 wgpu 设备上的纹理，独立适配层支持 Linux 的 Vulkan Video 和 DMA-BUF 导入。
- 颗粒使用种子生成的统计近似，去隔行采用边缘和运动信息，ST 2094 无锚点时使用近似曲线。这些模式未做标准一致性认证。

## 性能复现

```sh
cargo run --release --locked -p nocebo --example bench
```

基准将 1080p NV12、有限范围 BT.709、BT.1886 转为 sRGB RGBA8。无几何变换、额外效果或自定义钩子时，同尺寸转换可直接写出，省去一张 RGBA16Float 中间纹理。基线用恒等钩子强制两阶段处理。另测 Lanczos3 缩至 720p。

每组预热 5 帧后取 21 次墙钟时间的中位数。驻留帧每批 16 次提交后同步，按每帧报告，包含 CPU 提交开销。下载单测使用上一次输出。端到端包括上传、处理、读回和复制到 Vec。映射单测包括上传、处理和映射，回调不复制或写文件。各列独立计时，不能直接相加。初始化和计划创建单列，通用基线还包含钩子编译。

## 许可

自有代码采用 [Apache-2.0](LICENSE)。来源记录见 [NOTICE.md](NOTICE.md)。
