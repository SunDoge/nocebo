# nocebo-tensor

非泛型 `Tensor` 描述共享存储上的视图。`TensorType` 只描述逻辑形状、元素类型和轴顺序，可以独立用于 IR 构建。默认构建仅依赖 SNAFU。启用 `wgpu` feature 后可以持有 GPU 缓冲区和纹理。使用 nocebo 时也可通过 `nocebo::tensor` 访问这些类型。

## 零拷贝视图

`TensorType::new` 接受正整数维度，空形状表示标量。`Nchw` 与 `Nhwc` 要求四维，`Linear` 表示未命名的轴。线性视图的偏移和步长以字节为单位。`byte_len()` 计算逻辑数据量，不包含跨行间隙。

```rust
use nocebo_tensor::{DType, Layout, Storage, Tensor, TensorType};

let ty = TensorType::new(&[3, 4], DType::U8, Layout::Linear)?;
let image = Tensor::new(ty, Storage::from_bytes((0..12).collect()))?;
let row = image.slice(0, 1..2)?.reshape(&[4])?;
assert!(row.storage().shares_with(image.storage()));
assert_eq!(row.bytes(), Some([4, 5, 6, 7].as_slice()));
let columns = image.transpose(0, 1)?;
assert_eq!(columns.byte_strides(), Some([1, 4].as_slice()));
assert!(columns.bytes().is_none());
# Ok::<(), nocebo_tensor::Error>(())
```

`slice` 使用左闭右开区间。`reshape` 仅接受元素数不变的连续视图。重排轴或变形后使用未命名轴。只有连续的主存视图可直接读取为字节切片。当前接口不提供共享可变借用。

## 外部主存

`ManagedMemory` 独占一次性释放函数。转交给 `Storage` 后，所有视图通过引用计数共同保活原分配。最后一个所有者销毁时，释放函数收到原始基址和长度，即使最后保留的只是局部切片。构造失败时同样适用 Rust 的析构规则。

```rust
use nocebo_tensor::{ManagedMemory, Storage};
use std::ptr::NonNull;

let data = vec![3u8, 7, 11].into_boxed_slice();
let len = data.len();
let ptr = NonNull::new(Box::into_raw(data).cast::<u8>()).unwrap();
let release = Box::new(|base: NonNull<u8>, len: usize| {
    // 原分配来自同一长度的 Box<[u8]>，按原类型回收。
    let slice = std::ptr::slice_from_raw_parts_mut(base.as_ptr(), len);
    unsafe { drop(Box::from_raw(slice)) };
});
// 原分配已初始化，所有权唯一，允许任意线程读取和释放。
let allocation = unsafe { ManagedMemory::new(ptr, len, release) };
let storage = Storage::from_managed(allocation);
let other = storage.clone();
drop(storage);
assert_eq!(other.bytes().unwrap(), &[3, 7, 11]);
```

外部内存必须可由 CPU 读取，存活期间不得被其他代码写入或释放。释放函数需要支持在最后一个持有者所在的线程运行。设备指针不能传给 `ManagedMemory::new`。

## GPU 生命周期

`Storage::from_buffer` 接受线性缓冲区。`Storage::from_texture` 可持有纹理。当前 CNN 的纹理视图只接受单层、单采样、单 mip 的 NHWC 图像，形状为 `[1, H, W, 4]`，对应 U8 的 RGBA8Unorm 或 F16 的 RGBA16Float。驱动管理纹理布局，因此不能用线性视图操作切分。

外部纹理可通过 `Storage::external_texture` 附带 RAII 所有者。在原生平台，最后一次使用资源的命令提交后调用 `storage.retain_until_done(queue)`，使队列在完成前持有一份引用。应用须继续提交或轮询设备来推进回调。引用计数只管理生命周期，调用者仍需满足 HAL 导入契约，负责跨队列同步和写入权限。见 [FFmpeg 示例](../../examples/ffmpeg/src/interop.rs)。

## 自定义存储后端

原生平台的 `Storage` 内部持有 `Arc<dyn StorageBackend + Send + Sync>`。克隆或创建视图会共享同一个后端。外部 crate 可以直接传入已有的 `Arc`，用后端自身的 `Drop` 释放资源。wasm32 上允许仅在本线程使用的后端。

```rust
use nocebo_tensor::{Device, Storage, StorageBackend, StorageKind, Tensor, TensorType, DType, Layout};
use std::sync::Arc;

struct Frame([u8; 4]);
impl StorageBackend for Frame {
    fn device(&self) -> Device { Device::CPU }
    fn kind(&self) -> StorageKind { StorageKind(100) }
    fn byte_len(&self) -> Option<u64> { Some(self.0.len() as u64) }
    fn bytes(&self) -> Option<&[u8]> { Some(&self.0) }
}

let frame = Arc::new(Frame([1, 2, 3, 4]));
let storage = Storage::from_backend(frame.clone());
let ty = TensorType::new(&[4], DType::U8, Layout::LINEAR)?;
let tensor = Tensor::new(ty, storage)?;
assert_eq!(tensor.bytes().unwrap().as_ptr(), frame.0.as_ptr());
# Ok::<(), nocebo_tensor::Error>(())
```

默认的 `supports` 接受具有已知字节容量的 LINEAR、NCHW 和 NHWC 存储。自定义布局需由后端显式支持。对无法按字节寻址的资源，返回 `byte_len() == None` 并实现 `supports`，此时视图没有线性步长。

`DType::new(code, bits, lanes)` 按每个分量的位宽和分量数计算元素大小。当前要求位宽是 8 的正整数倍，分量数大于零。IR 能保留自定义类型和布局标识，具体算子仍需支持对应的数值格式。

## 绑定 WGSL storage buffer

启用 `wgpu` feature 后，可将已有 Buffer 的一段交给 Tensor。下面的例子要求 Buffer 具有 `STORAGE` 用途且至少有 4096 字节，着色器使用 `@group(0) @binding(0) var<storage, read> values: array<f32>;`。

```rust
# #[cfg(feature = "wgpu")]
# fn bind(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<(), nocebo_tensor::Error> {
use nocebo_tensor::{DType, Layout, Tensor, TensorType};

let ty = TensorType::new(&[1024], DType::F32, Layout::LINEAR)?;
let tensor = Tensor::from_buffer_slice(ty, buffer.slice(0..4096))?;
let entry = wgpu::BindGroupEntry {
    binding: 0,
    resource: wgpu::BindingResource::Buffer(tensor.storage_binding(&device.limits())?),
};
assert_eq!(tensor.buffer_slice()?.size(), 4096);
# Ok(())
# }
```

导入时只克隆 Buffer 句柄。后续切片的偏移基于原始 Buffer，绑定长度只覆盖视图。请使用所属设备的 limits。偏移须满足 `min_storage_buffer_offset_alignment`，长度须为 4 字节的倍数且不超过 `max_storage_buffer_binding_size`。非连续或不满足绑定要求的视图会返回错误，库不会自动复制或扩大范围。调用方负责匹配 WGSL 元素类型、数组步长和读写权限。

`buffer_slice()` 只要求连续，可用于其他 wgpu 操作。映射和拷贝各自的用途及对齐要求仍然适用。GPU 资源不会通过 `Tensor::bytes()` 自动回读。
