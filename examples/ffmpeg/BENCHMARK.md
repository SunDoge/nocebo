# FFmpeg 共享纹理播放实测

在 Linux 上用 FFmpeg 7.1.6、wgpu 31.0.1 和 release 构建测试。RTX 5080 使用 NVIDIA 620.70.10，Intel Arrow Lake 集显使用 Mesa 25.0.7。测试源是 FFmpeg testsrc2 编码的本地 MP4。4K 文件用 PQ 和 BT.2020 元数据触发色调映射，画面校验只比较路径一致性。

## 离屏吞吐量

每次启动独立进程，处理完整文件，无跳帧。计时从启动解码线程前到最后一次 GPU 等待完成，包含解码器和渲染管线初始化，不含文件探测、设备创建、音频和窗口呈现。统一输出 960×540 BGRA8 sRGB。以下数字单位为帧/秒。短片和系统负载会带来波动。

| GPU | 输入 | 后端 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 中位数 | 相对主存回传 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5080 | 1080p | cuda | 298.70 | 348.21 | 370.39 | 373.17 | 377.08 | 370.39 | 1.00× |
| RTX 5080 | 1080p | vulkan | 868.12 | 1573.94 | 1699.73 | 1678.49 | 1733.19 | 1678.49 | 4.53× |
| RTX 5080 | 4K | cuda | 55.40 | 94.62 | 97.85 | 104.58 | 107.01 | 97.85 | 1.00× |
| RTX 5080 | 4K | vulkan | 380.84 | 485.92 | 481.51 | 483.04 | 481.24 | 481.51 | 4.92× |
| Intel ARL | 1080p | vaapi | 211.97 | 67.15 | 195.56 | 218.39 | 228.05 | 211.97 | 1.00× |
| Intel ARL | 1080p | dmabuf | 292.53 | 214.84 | 352.05 | 501.07 | 536.46 | 352.05 | 1.66× |
| Intel ARL | 4K | vaapi | 26.27 | 37.08 | 36.82 | 43.54 | 39.63 | 37.08 | 1.00× |
| Intel ARL | 4K | dmabuf | 98.78 | 101.40 | 120.06 | 136.51 | 137.80 | 120.06 | 3.24× |

NVIDIA 的两条路径还切换了 FFmpeg 硬解后端，倍率反映整条管线的差异。Intel 的两条路径均使用 VA-API。零拷贝指解码表面由 GPU 直接采样，免去主存下载、重新打包和上传。颜色处理、缩放和呈现仍会写入渲染目标。

## 窗口和像素检查

在 X11 环境按时间戳播放，首帧成功呈现后启动时钟。最后一轮两块 GPU 均呈现了 240/240 帧 H.264 1080p60 和 180/180 帧 HEVC Main10 2160p60。此前 Intel 4K 测试曾跳过两帧。计数来自应用成功提交呈现的帧数，无法判断显示器实际扫描输出的帧数。

两块 GPU 对两个文件分别比较前 6 帧。软件解码与零拷贝硬解的时间戳一致，渲染结果各通道最大字节差均为 0。另用带 AAC 音轨的 638×358 H.264 文件验证非对齐尺寸和虚拟声卡输出，两块 GPU 均呈现 48/48 帧。

## 复现

在 `examples/ffmpeg` 下执行。生成同类测试片需支持 NVENC 的 FFmpeg，已有视频可直接用于后续步骤。以下驱动路径按本机安装布局填写。

```bash
ffmpeg -f lavfi -i testsrc2=size=1920x1080:rate=60:duration=4 -c:v h264_nvenc -preset p4 -bf 3 1080.mp4
ffmpeg -f lavfi -i testsrc2=size=3840x2160:rate=60:duration=3 -pix_fmt p010le -c:v hevc_nvenc -preset p4 -profile:v main10 -color_trc smpte2084 -color_primaries bt2020 -colorspace bt2020nc -b:v 30M main10.mp4
ffmpeg -i main10.mp4 -c copy -bsf:v hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9 pq.mp4
cargo build --locked --release
for run in 1 2 3 4 5; do
  for gpu in intel nvidia; do
    export VK_DRIVER_FILES="/usr/share/vulkan/icd.d/${gpu}_icd.json"
    if [ "$gpu" = intel ]; then modes="vaapi dmabuf"; else modes="cuda vulkan"; fi
    for file in 1080.mp4 pq.mp4; do
      for mode in $modes; do
        target/release/nocebo-ffmpeg --benchmark --hwaccel "$mode" "$file"
      done
    done
  done
done
unset VK_DRIVER_FILES
```

移除 `--benchmark` 并加上 `--mute` 即可检查窗口播放。像素测试命令见[播放性能与画面校验](../../README.md#播放性能与画面校验)。
