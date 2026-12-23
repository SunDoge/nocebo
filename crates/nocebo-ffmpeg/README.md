# nocebo-ffmpeg

独立的 Rust 适配层，动态链接系统 FFmpeg。默认支持软件帧、硬件帧下载、颜色元数据和时间轴预览。Linux 的 `vulkan` feature 增加 Vulkan Video 和 VA-API DMA-BUF 共享纹理输入。窗口、音频、解复用和播放时钟归宿主管理。

它有独立的 Cargo workspace 和锁文件。主工作区无需 FFmpeg。构建适配层需要 pkg-config、libclang、libavutil、libavcodec、libavformat 和 libswscale 开发文件。共享纹理路径还需要 Vulkan 开发文件。当前在 Linux、FFmpeg 7.1 上验证。

```sh
cargo test --manifest-path crates/nocebo-ffmpeg/Cargo.toml --locked
cargo test --manifest-path crates/nocebo-ffmpeg/Cargo.toml --locked --features vulkan
```

## 接收软件帧

已有自己的 C 绑定时，可用 `unsafe { retain_frame(raw) }` 获取独立的 FFmpeg 引用。指针必须来自与本库 ABI 一致的 FFmpeg，且在调用期间有效。底层像素仍受 FFmpeg 的写时复制规则约束。使用 ffmpeg-next 时可以直接传入 `Video`。

```rust
use nocebo::{ColorControls, Renderer};
use nocebo_ffmpeg::{Converter, Result, ff::frame::Video};

fn preview(gpu: &Renderer, frame: &Video) -> Result<Vec<u8>> {
    Converter::default().preview_rgba8(gpu, frame, [320, 180], ColorControls::default())
}
```

`preview_rgba8` 返回紧密排列的 RGBA8，包含等比缩放、画面旋转和黑边。隔行帧预览重建第一场。连续播放应复用 `Converter` 和 `Playback`。用 `Converter::pack(frame, metadata)` 获取描述和紧密排列的数据。软件解码时两项参数传同一帧，下载硬件帧时第二项传原帧。原生格式支持负行跨度，其余格式通过 libswscale 转 RGBA8。

## 硬件帧

- `open_decoder` 接收未打开的解码器、硬件模式、可选设备和为缓冲保留的额外硬件帧数。CUDA、VA-API 和 VideoToolbox 可用 `Hardware::download` 下载到主存。VideoToolbox 尚未在 macOS 实机验证。
- 共享纹理模式先通过 `interop::open` 创建设备和队列，交给 `Renderer::from_device`，再把同一设备传给 `open_decoder`。输入支持 NV12 和 P010。用 `interop::format` 和 `Description::new` 创建匹配的渲染计划。
- `interop::submit` 和 `interop::set_neighbor` 接受 `Arc<Video>`。调用者必须保证硬件帧来自对应的解码器，并且导入期间独占队列提交权。引用由 GPU 回调保活。调用者需继续提交或轮询设备，推进回调。
- `metadata::presentations` 输出以秒计的时间和几何参数。逐行帧输出一次，隔行帧按场序输出两次。在相邻帧不完整、格式不同、跳转或丢帧后将 `neighbors_ready` 设为 false，使用 Bob。采用运动自适应模式时，在提交当前帧前更新两个邻帧。每个场序和固定几何配置可各自复用一个计划。

## HDR

`Description::settings` 处理 PQ、HLG 和 SDR。HDR 峰值依次采用有效 MaxCLL、母版峰值和 1000 nit 默认值。单层 Dolby Vision 使用 FFmpeg 已解析的 `AV_FRAME_DATA_DOVI_METADATA`，支持多项式和 MMR。创建计划时将 `metadata::dolby_vision` 的结果借给 `Effects::dovi`，后续在提交每帧前调用 `Plan::set_dovi`。映射出现或消失时重建计划。适配层不解析裸 RPU，不自动解码增强层，需要残差时返回错误。

示例见 [解码线程](../../examples/ffmpeg/src/decode.rs) 和 [GPU 对照测试](../../examples/ffmpeg/src/bench.rs)。
