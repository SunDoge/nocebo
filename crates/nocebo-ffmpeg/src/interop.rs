//! Linux Vulkan Video and VA-API DMA-BUF import. Serialize queue access during import.
use crate::{Error, Hardware, Result};
use ash::{ext, khr, vk, vk::Handle};
use ffmpeg_next::{self as ff, ffi::*, frame::Video};
use nocebo::{Format, Neighbor, Plan, Renderer, tensor::Storage, wgpu};
use std::{ffi::CStr, os::fd::BorrowedFd, sync::Arc};
use wgpu::hal::{self, api::Vulkan as Vk};

#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals
)]
mod av {
    use super::{AVHWDeviceContext, AVHWFramesContext};
    include!(concat!(env!("OUT_DIR"), "/interop.rs"));
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::Interop {
        reason: e.to_string(),
    }
}

fn families(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<[u32; 2]> {
    // Keep FFmpeg submissions off wgpu's graphics queue (family zero).
    let props = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    [vk::QueueFlags::COMPUTE, vk::QueueFlags::VIDEO_DECODE_KHR]
        .map(|flag| {
            props
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, p)| p.queue_flags.contains(flag))
                .map(|(i, _)| i as u32)
        })
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .and_then(|q| q.try_into().ok())
        .ok_or_else(|| err("missing dedicated compute or decode family"))
}

const VIDEO_CODECS: [(&CStr, vk::VideoCodecOperationFlagsKHR, ff::codec::Id); 3] = [
    (
        khr::video_decode_h264::NAME,
        vk::VideoCodecOperationFlagsKHR::DECODE_H264,
        ff::codec::Id::H264,
    ),
    (
        khr::video_decode_h265::NAME,
        vk::VideoCodecOperationFlagsKHR::DECODE_H265,
        ff::codec::Id::HEVC,
    ),
    (
        khr::video_decode_av1::NAME,
        vk::VideoCodecOperationFlagsKHR::DECODE_AV1,
        ff::codec::Id::AV1,
    ),
];

pub fn open(adapter: &wgpu::Adapter, mode: Hardware) -> Result<(wgpu::Device, wgpu::Queue)> {
    if !mode.direct() {
        return Err(Error::Unsupported);
    }
    let a = unsafe { adapter.as_hal::<Vk>() }.ok_or_else(|| err("Vulkan adapter required"))?;
    let mut desc = wgpu::DeviceDescriptor::default();
    let mut queues = Vec::new();
    let video = matches!(mode, Hardware::Vulkan);
    let extensions: &[&CStr] = if video {
        desc.required_features = wgpu::Features::TEXTURE_FORMAT_NV12
            | wgpu::Features::TEXTURE_FORMAT_P010
            | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM;
        let [compute, decode] =
            families(a.shared_instance().raw_instance(), a.raw_physical_device())?;
        if compute == decode {
            return Err(err("separate decode and compute queues required"));
        }
        queues.extend([compute, decode]);
        &[
            khr::video_queue::NAME,
            khr::video_decode_queue::NAME,
            khr::synchronization2::NAME,
        ]
    } else {
        &[
            ext::queue_family_foreign::NAME,
            ext::external_memory_dma_buf::NAME,
            ext::image_drm_format_modifier::NAME,
            khr::external_memory_fd::NAME,
        ]
    };
    desc.required_features |= adapter.features() & wgpu::Features::PIPELINE_CACHE;
    if !adapter.features().contains(desc.required_features) {
        return Err(err(format!(
            "missing {:?}",
            desc.required_features - adapter.features()
        )));
    }
    for name in extensions {
        if !a.physical_device_capabilities().supports_extension(name) {
            return Err(err(name.to_string_lossy()));
        }
    }
    let mut enabled = extensions.to_vec();
    if video {
        enabled.extend(
            VIDEO_CODECS
                .iter()
                .map(|&(name, _, _)| name)
                .filter(|name| a.physical_device_capabilities().supports_extension(name)),
        );
    }
    let mut sync = vk::PhysicalDeviceSynchronization2Features::default();
    if video {
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut sync);
        unsafe {
            a.shared_instance()
                .raw_instance()
                .get_physical_device_features2(a.raw_physical_device(), &mut features);
        }
        if sync.synchronization2 == 0 {
            return Err(err("synchronization2 unavailable"));
        }
    }
    // Supported extensions only. The extra queue families are reserved for FFmpeg.
    let opened = unsafe {
        a.open_with_callback(
            desc.required_features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(|args| {
                for name in &enabled {
                    if !args.extensions.contains(name) {
                        args.extensions.push(name);
                    }
                }
                for family in queues {
                    args.queue_create_infos.push(
                        vk::DeviceQueueCreateInfo::default()
                            .queue_family_index(family)
                            .queue_priorities(&[1.0]),
                    );
                }
                if video {
                    args.create_info.p_next = std::ptr::from_ref(&sync).cast();
                }
            })),
        )
    }
    .map_err(|e| err(format!("{e:?}")))?;
    drop(a);
    Ok(unsafe { adapter.create_device_from_hal::<Vk>(opened, &desc) }?)
}

// The device context can outlive the decoder while textures are in flight.
struct Owner {
    _device: wgpu::Device,
    instance: Vec<*const std::ffi::c_char>,
    device: Vec<*const std::ffi::c_char>,
}
unsafe extern "C" fn free_owner(ctx: *mut AVHWDeviceContext) {
    unsafe {
        drop(Box::from_raw((*ctx).user_opaque.cast::<Owner>()));
    }
}
pub(crate) fn configure(
    codec: &mut ff::codec::decoder::Decoder,
    device: &wgpu::Device,
) -> Result<()> {
    let d = unsafe { device.as_hal::<Vk>() }.ok_or(Error::Unsupported)?;
    let i = d.shared_instance();
    let [compute, decode] = families(i.raw_instance(), d.raw_physical_device())?;
    let mut caps = vk::VideoCodecOperationFlagsKHR::empty();
    let mut supported = false;
    for (name, flag, id) in VIDEO_CODECS {
        if d.enabled_device_extensions().contains(&name) {
            caps |= flag;
            supported |= id == codec.id();
        }
    }
    if !supported {
        return Err(err(format!(
            "Vulkan Video does not support {:?} on the selected adapter",
            codec.id()
        )));
    }
    let owner = Box::new(Owner {
        _device: device.clone(),
        instance: i.extensions().iter().map(|x| x.as_ptr()).collect(),
        device: d
            .enabled_device_extensions()
            .iter()
            .map(|x| x.as_ptr())
            .collect(),
    });
    // Allocate an FFmpeg wrapper for the borrowed device. av_hwdevice_ctx_init
    // does not take ownership of user-provided Vulkan handles.
    unsafe {
        if !(*codec.as_ptr()).hw_device_ctx.is_null() {
            return Err(err("decoder already has a device"));
        }
        let reference = av_hwdevice_ctx_alloc(AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN);
        if reference.is_null() {
            return Err(err("av_hwdevice_ctx_alloc"));
        }
        (*codec.as_mut_ptr()).hw_device_ctx = reference;
        (*codec.as_mut_ptr()).get_format = Some(crate::hardware::select::<2>);
        let ctx = &mut *(*reference).data.cast::<AVHWDeviceContext>();
        let v = &mut *ctx.hwctx.cast::<av::AVVulkanDeviceContext>();
        // ash and bindgen describe the same Vulkan ABI with distinct handle types.
        v.get_proc_addr = std::mem::transmute::<
            Option<vk::PFN_vkGetInstanceProcAddr>,
            av::PFN_vkGetInstanceProcAddr,
        >(Some(i.entry().static_fn().get_instance_proc_addr));
        v.inst = i.raw_instance().handle().as_raw() as _;
        v.phys_dev = d.raw_physical_device().as_raw() as _;
        v.act_dev = d.raw_device().handle().as_raw() as _;
        v.device_features.sType = vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as _;
        v.enabled_inst_extensions = owner.instance.as_ptr();
        v.nb_enabled_inst_extensions = owner.instance.len() as _;
        v.enabled_dev_extensions = owner.device.as_ptr();
        v.nb_enabled_dev_extensions = owner.device.len() as _;
        ctx.user_opaque = Box::into_raw(owner).cast();
        ctx.free = Some(free_owner);
        #[cfg(fixed_queues)]
        {
            v.queue_family_index = 0;
            v.nb_graphics_queues = 1;
            v.queue_family_encode_index = -1;
            v.queue_family_tx_index = compute as i32;
            v.queue_family_comp_index = compute as i32;
            v.queue_family_decode_index = decode as i32;
            v.nb_tx_queues = 1;
            v.nb_comp_queues = 1;
            v.nb_decode_queues = 1;
        }
        v.qf[0] = av::AVVulkanDeviceQueueFamily {
            idx: compute as i32,
            num: 1,
            flags: (vk::QueueFlags::TRANSFER | vk::QueueFlags::COMPUTE).as_raw(),
            video_caps: 0,
        };
        v.qf[1] = av::AVVulkanDeviceQueueFamily {
            idx: decode as i32,
            num: 1,
            flags: vk::QueueFlags::VIDEO_DECODE_KHR.as_raw(),
            video_caps: caps.as_raw(),
        };
        v.qf[2] = av::AVVulkanDeviceQueueFamily {
            idx: 0,
            num: 1,
            flags: vk::QueueFlags::GRAPHICS.as_raw(),
            video_caps: 0,
        };
        v.nb_qf = 3;
        let rc = av_hwdevice_ctx_init(reference);
        if rc < 0 {
            return Err(ff::Error::from(rc).into());
        }
    }
    Ok(())
}

fn context(frame: &Video) -> Result<*mut AVHWFramesContext> {
    // Hardware frames keep their frames context alive for their entire lifetime.
    let r = unsafe { (*frame.as_ptr()).hw_frames_ctx };
    if r.is_null() {
        return Err(err("decoder returned a software frame"));
    }
    Ok(unsafe { (*r).data.cast() })
}
pub fn format(frame: &Video) -> Result<Format> {
    match unsafe { (*context(frame)?).sw_format } {
        AVPixelFormat::AV_PIX_FMT_NV12 => Ok(Format::Nv12),
        AVPixelFormat::AV_PIX_FMT_P010LE => Ok(Format::P010),
        x => Err(err(format!("unsupported GPU pixel format {x:?}"))),
    }
}

/// Submit a decoder surface using the renderer's device and queue.
///
/// # Safety
/// Use an unmodified FFmpeg hardware frame from this adapter, configured
/// through `open` and `open_decoder`. Serialize submissions to
/// this queue until the call returns. Do not mutate or reuse the surface.
pub unsafe fn submit(gpu: &Renderer, plan: &mut Plan, frame: &Arc<Video>) -> Result<()> {
    import(gpu, plan, frame, None)
}
/// Snapshot a hardware reference for deinterlacing, without host readback.
///
/// # Safety
/// Same ownership and exclusive queue access requirements as [submit].
pub unsafe fn set_neighbor(
    gpu: &Renderer,
    plan: &mut Plan,
    side: Neighbor,
    frame: &Arc<Video>,
) -> Result<()> {
    import(gpu, plan, frame, Some(side))
}
fn import(
    gpu: &Renderer,
    plan: &mut Plan,
    frame: &Arc<Video>,
    side: Option<Neighbor>,
) -> Result<()> {
    let format = format(frame)?;
    if !plan.belongs_to(gpu) || plan.input_layout() != (format, [frame.width(), frame.height()]) {
        return Err(err("decoder and plan device, format or extent mismatch"));
    }
    let d = unsafe { gpu.device().as_hal::<Vk>() }.ok_or(Error::Unsupported)?;
    match frame.format() {
        ff::format::Pixel::VULKAN => {
            // SAFETY: FFmpeg holds both contexts for the lifetime of this frame.
            let c = unsafe { &*context(frame)? };
            let ctx = unsafe { c.device_ctx.as_ref() }.ok_or(Error::Unsupported)?;
            if ctx.type_ != AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN
                || c.hwctx.is_null()
                || ctx.hwctx.is_null()
                || unsafe { (*ctx.hwctx.cast::<av::AVVulkanDeviceContext>()).act_dev } as u64
                    != d.raw_device().handle().as_raw()
            {
                return Err(err("Vulkan frame belongs to another device"));
            }
            drop(d);
            vulkan(gpu, plan, frame, format, side)
        }
        ff::format::Pixel::VAAPI => {
            drop(d);
            dmabuf(gpu, plan, frame, format, side)
        }
        _ => Err(err("unexpected GPU surface")),
    }
}
type T = wgpu::TextureFormat;
fn descriptor(width: u32, height: u32, format: T) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        format,
        dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}
fn hal_desc(d: &wgpu::TextureDescriptor) -> hal::TextureDescriptor<'static> {
    hal::TextureDescriptor {
        label: None,
        size: d.size,
        format: d.format,
        dimension: d.dimension,
        mip_level_count: 1,
        sample_count: 1,
        usage: wgpu::TextureUses::RESOURCE,
        view_formats: vec![],
        texture_binding_view_dimension: None,
        memory_flags: hal::MemoryFlags::empty(),
    }
}

const READ: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
fn transition(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: u32,
    dst: u32,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(src)
        .dst_queue_family_index(dst)
        .src_access_mask(if old == READ {
            vk::AccessFlags::SHADER_READ
        } else {
            vk::AccessFlags::empty()
        })
        .dst_access_mask(if new == READ {
            vk::AccessFlags::SHADER_READ
        } else {
            vk::AccessFlags::empty()
        })
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )
}
// Submit on the same queue as nocebo. Only the event thread submits work here.
fn barriers(gpu: &Renderer, list: &[vk::ImageMemoryBarrier]) {
    let mut encoder = gpu.device().create_command_encoder(&Default::default());
    // SAFETY: all images belong to this device and the caller retains them
    // until GPU completion. No wgpu commands are recorded inside the callback.
    unsafe {
        let d = gpu.device().as_hal::<Vk>().unwrap();
        encoder.as_hal_mut::<Vk, _, _>(|cmd| {
            d.raw_device().cmd_pipeline_barrier(
                cmd.unwrap().raw_handle(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                list,
            )
        });
    }
    gpu.queue().submit([encoder.finish()]);
}

fn vulkan(
    gpu: &Renderer,
    plan: &mut Plan,
    frame: &Arc<Video>,
    format: Format,
    side: Option<Neighbor>,
) -> Result<()> {
    // SAFETY: this decoder was configured with the renderer's own VkDevice.
    // The AVFrame holds the image, its memory and its timeline semaphore.
    unsafe {
        let c = context(frame)?;
        let f = &*(*c).hwctx.cast::<av::AVVulkanFramesContext>();
        let ptr = (*frame.as_ptr()).data[0].cast::<av::AVVkFrame>();
        let (t, raw) = match format {
            Format::Nv12 => (T::NV12, vk::Format::G8_B8R8_2PLANE_420_UNORM),
            Format::P010 => (
                T::P010,
                vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
            ),
            _ => return Err(Error::Unsupported),
        };
        if ptr.is_null()
            || f.format[0] != raw.as_raw() as u32
            || f.format[1] != 0
            || f.nb_layers > 1
            || f.usage & vk::ImageUsageFlags::SAMPLED.as_raw() == 0
            || f.img_flags & vk::ImageCreateFlags::MUTABLE_FORMAT.as_raw() == 0
        {
            return Err(err("expected a sampleable multiplanar decoder image"));
        }
        let desc = descriptor((*c).width as _, (*c).height as _, t);
        let image = vk::Image::from_raw((*ptr).img[0] as _);
        let keep = frame.clone();
        let texture = gpu.device().as_hal::<Vk>().unwrap().texture_from_raw(
            image,
            &hal_desc(&desc),
            Some(Box::new(move || drop(keep))),
            hal::vulkan::TextureMemory::External,
        );
        let texture = gpu.device().create_texture_from_hal::<Vk>(
            texture,
            &desc,
            wgpu::TextureUses::RESOURCE,
            true,
        );
        let (Some(lock), Some(unlock)) = (f.lock_frame, f.unlock_frame) else {
            return Err(err("no frame locks"));
        };
        lock(c, ptr);
        let v = &mut *ptr;
        if v.queue_family[0] != vk::QUEUE_FAMILY_IGNORED {
            unlock(c, ptr);
            return Err(err("decoder image does not use concurrent sharing"));
        }
        let sem = vk::Semaphore::from_raw(v.sem[0] as _);
        let value = v.sem_value[0];
        let layout = vk::ImageLayout::from_raw(v.layout[0] as i32);
        gpu.queue().as_hal::<Vk>().unwrap().add_wait_semaphore(
            sem,
            Some(value),
            vk::PipelineStageFlags::ALL_COMMANDS,
        );
        barriers(
            gpu,
            &[transition(
                image,
                layout,
                READ,
                vk::QUEUE_FAMILY_IGNORED,
                vk::QUEUE_FAMILY_IGNORED,
            )],
        );
        // Return the image to FFmpeg's timeline even on a rejected plan.
        let result = match side {
            Some(side) => plan.set_texture_neighbor(side, &texture),
            None => plan.submit_multiplanar(&texture).map(|_| ()),
        };
        gpu.queue()
            .as_hal::<Vk>()
            .unwrap()
            .add_signal_semaphore(sem, Some(value + 1));
        gpu.queue().submit([]);
        // The raw semaphore must outlive the final signal submission too.
        Storage::external_texture(texture, Box::new(frame.clone())).retain_until_done(gpu.queue());
        v.sem_value[0] = value + 1;
        v.layout[0] = READ.as_raw() as _;
        v.access[0] = vk::AccessFlags::SHADER_READ.as_raw();
        unlock(c, ptr);
        result?;
    }
    Ok(())
}

fn dmabuf(
    gpu: &Renderer,
    plan: &mut Plan,
    frame: &Arc<Video>,
    format: Format,
    side: Option<Neighbor>,
) -> Result<()> {
    let mut drm = Video::empty();
    // READ requests VA surface synchronization before the PRIME export.
    // DIRECT forbids a fallback copy. The mapped frame owns all exported fds.
    unsafe {
        (*drm.as_mut_ptr()).format = AVPixelFormat::AV_PIX_FMT_DRM_PRIME as i32;
        let rc = av_hwframe_map(
            drm.as_mut_ptr(),
            frame.as_ptr(),
            (AV_HWFRAME_MAP_READ as i32) | (AV_HWFRAME_MAP_DIRECT as i32),
        );
        if rc < 0 {
            return Err(ff::Error::from(rc).into());
        }
        let desc = (*drm.as_ptr()).data[0]
            .cast::<AVDRMFrameDescriptor>()
            .as_ref()
            .ok_or(Error::Unsupported)?;
        if desc.nb_layers != 2 || !(1..=desc.objects.len() as i32).contains(&desc.nb_objects) {
            return Err(err("expected two DRM layers"));
        }
        let formats = match format {
            Format::Nv12 => [(T::R8Unorm, b"R8  "), (T::Rg8Unorm, b"GR88")],
            Format::P010 => [(T::R16Uint, b"R16 "), (T::Rg16Uint, b"GR32")],
            _ => return Err(Error::Unsupported),
        };
        let mut textures = Vec::new();
        let mut acquire = Vec::new();
        let mut release = Vec::new();
        let d = gpu.device().as_hal::<Vk>().unwrap();
        let family = d.queue_family_index();
        for (i, (t, code)) in formats.into_iter().enumerate() {
            let layer = &desc.layers[i];
            let p = &layer.planes[0];
            if layer.format != u32::from_le_bytes(*code)
                || layer.nb_planes != 1
                || p.object_index < 0
                || p.object_index >= desc.nb_objects
                || p.offset < 0
                || p.pitch <= 0
            {
                return Err(err("unsupported DRM plane layout"));
            }
            let obj = &desc.objects[p.object_index as usize];
            if obj.fd < 0 {
                return Err(err("invalid DMA-BUF fd"));
            }
            let size = 1 << i;
            let td = descriptor(
                frame.width().div_ceil(size),
                frame.height().div_ceil(size),
                t,
            );
            let fd = BorrowedFd::borrow_raw(obj.fd)
                .try_clone_to_owned()
                .map_err(err)?;
            let raw = d
                .texture_from_dmabuf_fd(
                    fd,
                    &hal_desc(&td),
                    obj.format_modifier,
                    p.pitch as _,
                    p.offset as _,
                )
                .map_err(|e| err(format!("DMA-BUF import {e:?}")))?;
            let image = raw.raw_handle();
            acquire.push(transition(
                image,
                vk::ImageLayout::GENERAL,
                READ,
                vk::QUEUE_FAMILY_FOREIGN_EXT,
                family,
            ));
            release.push(transition(
                image,
                READ,
                vk::ImageLayout::GENERAL,
                family,
                vk::QUEUE_FAMILY_FOREIGN_EXT,
            ));
            textures.push(gpu.device().create_texture_from_hal::<Vk>(
                raw,
                &td,
                wgpu::TextureUses::RESOURCE,
                true,
            ));
        }
        drop(d);
        barriers(gpu, &acquire);
        let planes = [&textures[0], &textures[1]];
        let result = match side {
            Some(side) => plan.set_yuv_neighbor(side, &planes),
            None => plan.submit_yuv_textures(&planes).map(|_| ()),
        };
        barriers(gpu, &release);
        // Do not let the decoder recycle a surface still being sampled.
        let owner = Arc::new((frame.clone(), drm));
        for texture in textures {
            Storage::external_texture(texture, Box::new(owner.clone()))
                .retain_until_done(gpu.queue());
        }
        result?;
    }
    Ok(())
}
