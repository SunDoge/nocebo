# Anime4K x2 播放实验

在 `examples/ffmpeg` 下执行。指向自己信任的 `plico-player` 构建产物。这里的 `anime4k.rs` 是包含 S、M、L 三组 Layer 数组和 WGSL 字符串的生成文件，区别于同名的转换器和播放器源码。

```bash
cargo build --release --locked
export NOCEBO_ANIME4K="$(find "$HOME/code/projects/plico-player/.anvix/cargo/release/build/plico-player" -name anime4k.rs -path '*/out/*' -print -quit)"
target/release/nocebo-ffmpeg --hwaccel vulkan --anime4k l movie.mp4
target/release/nocebo-ffmpeg --hwaccel dmabuf --anime4k s movie.mp4
```

也可用 `--model /path/to/out/anime4k.rs` 显式指定文件。解析器只读取约定格式的层描述和 WGSL，由 GPU 执行受信任的着色器。它不会编译或执行外部 Rust。nocebo 仓库不包含该文件、模型权重或 plico-player 源码。外部项目的 Anime4K 着色器目录附有 bloc97 的 MIT 许可，主项目另有其许可。

**按空格暂停，按 A 对比同一帧。** 窗口标题中的 Original 表示对编码后的原分辨率视频进行双线性采样，Anime4K 表示对 CNN x2 的输出采样。播放时按预算提前推理，超时或跳过推理时显示原图。暂停时会补算跳过的当前帧，之后按 A 可切换两张 GPU 纹理。播放过程中 Original 模式仍会预取，以便随时对比。要禁用推理，启动时省略 `--anime4k`。窗口小于源图像时仍会先生成完整的双倍图像，再按比例缩小，建议放大窗口观察线条和边缘。

## 流式播放

窗口播放自动使用 [IR 时间调度](../../crates/nocebo-ir/README.md) 和 [运行时](../../crates/nocebo-runtime/README.md)。`--buffer-frames N` 指定提前缓冲的帧数，取值 1 到 7，默认 3。播放器先准备首帧和最多 N 个后续帧，再启动音视频时钟。短片末尾或视频格式切换时只预取可用的同格式帧。各帧单独保留输入和输出，计算管线和特征图共享。1080p 输入和 2× 输出的 RGBA8 每槽约占 39.6 MiB，默认四槽合计约 158.2 MiB。加深缓冲会增加启动等待和显存占用。播放器按 PTS 选择帧，短时间轮询 GPU 完成状态，队列积压时减少推理。退出时打印最后一个视频计划的推理统计。`--benchmark` 沿用单槽逐帧推理，以便测量完整模型吞吐量。

## 执行过程

1. 复用普通播放路径的解码和颜色处理，以源尺寸输出 SDR sRGB RGBA8。HDR 会先映射到 SDR。
2. [独立的 Pliron 子图](../../crates/nocebo-ir/src/dialect.rs)将输入编号解析为 SSA 值，跟踪最后一次读取，分配 RGBA16Float 特征纹理。[GPU 执行器](../../crates/nocebo/src/cnn.rs)按层创建计算管线和绑定组，最后执行像素重排。当前保留外部 WGSL 的卷积边界，没有跨层融合。
3. 输入图像的显示变换与所有 CNN 层共用一次命令提交。输出为两倍宽高的 RGBA8，窗口重绘、调整大小和对比时重用已计算的结果。模型和图形资源按视频描述复用。

| 模型 | GPU 计算层 | 同时分配的特征纹理 | 1080p 特征纹理理论占用 |
| --- | ---: | ---: | ---: |
| S | 5 | 2 | 31.6 MiB |
| M | 9 | 8 | 126.6 MiB |
| L | 10 | 5 | 79.1 MiB |

M 在汇合层需要同时读取七张特征图，因而比 L 占用更多特征纹理。表格只计算特征图有效像素，不含解码表面、源图、输出、驱动分配对齐或其他渲染资源。原转换产物已有槽位复用，表中数字表示本次 SSA 分配结果，未主张比原播放器节省更多显存。

## 双 GPU 实测

同一段 1920×1080、30 fps、AV1 视频前 160 帧，3840×2160 离屏输出。每组启动三个独立进程，取帧率中位数。前一个数字为包含解码器初始化和管线创建的全程帧率，后一个数字为排除前 8 帧后的帧率。未清空驱动缓存。测试包含解码、渲染和等待 GPU 完成，不含音频或窗口呈现。

| 模式 | RTX 5080 Vulkan Video，fps | Intel Arrow Lake VA-API，fps |
| --- | ---: | ---: |
| 默认播放缩放 | 967 / 1335 | 143 / 155 |
| S | 1020 / 1392 | 107 / 113 |
| M | 857 / 1243 | 61 / 63 |
| L | 704 / 974 | 29 / 30 |

默认模式用 nocebo 的常规缩放和颜色处理。CNN 模式在源分辨率完成颜色处理，放大由神经网络承担。两者处理顺序不同，帧率差异不能单独归因于卷积成本。短片测试也不能保证持续播放不丢帧。

```bash
target/release/nocebo-ffmpeg --benchmark --double --frames 160 --hwaccel vulkan --anime4k m movie.mp4
cargo test --release --locked cnn_display_matches_model_output -- --ignored --nocapture
```

`--double` 将离屏目标改为输入的双倍尺寸，普通播放时不需要该参数。测试使用 127×73 非对齐图案，检查三档模型相互有差异、换帧更新、输出与 sRGB 呈现的逐通道差异不超过 1，以及切换前后画面一致。此检查不评估主观画质，也未与原 GLSL 模型逐像素对比。

## 窗口播放

另取同一 AV1 文件开头 3 秒，以 960×540 窗口和虚拟音频设备按时间戳播放。网络仍计算完整 3840×2160 结果。Intel 集显 S 档三轮均呈现 90/90 帧。M 档初测 85/90，复测三轮为 89、88、89 帧。RTX 5080 的 M 档初测为 90/90 帧。计数反映提交到窗口的帧数，不代表显示器扫描输出。
