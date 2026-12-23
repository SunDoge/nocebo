use nocebo_tensor::{DType, Error, Layout, ManagedMemory, Storage, Tensor, TensorType};
use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn managed(drops: Arc<AtomicUsize>) -> Storage {
    let data = (0u8..24).collect::<Vec<_>>().into_boxed_slice();
    let size = data.len();
    let ptr = NonNull::new(Box::into_raw(data).cast::<u8>()).unwrap();
    let release = Box::new(move |base: NonNull<u8>, len: usize| {
        assert_eq!(len, 24);
        assert_eq!(drops.fetch_add(1, Ordering::SeqCst), 0);
        // SAFETY: the constructor transferred a Box<[u8]> with the same length.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                base.as_ptr(),
                len,
            )));
        }
    });
    // SAFETY: the box is initialized, immutable and has no other owners.
    Storage::from_managed(unsafe { ManagedMemory::new(ptr, size, release) })
}

#[test]
fn final_view_releases_foreign_allocation_on_another_thread() {
    let drops = Arc::new(AtomicUsize::new(0));
    let ty = TensorType::new(&[3, 4], DType::F16, Layout::Linear).unwrap();
    let base = Tensor::new(ty, managed(drops.clone())).unwrap();
    let view = base.slice(0, 1..3).unwrap().reshape(&[8]).unwrap();
    assert!(view.storage().shares_with(base.storage()));
    assert_eq!(view.byte_offset(), 8);
    assert_eq!(view.bytes().unwrap(), &base.bytes().unwrap()[8..]);
    let another = view.clone();
    drop((base, view));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    std::thread::spawn(move || assert_eq!(another.bytes().unwrap()[15], 23))
        .join()
        .unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn failed_creation_releases_storage() {
    let drops = Arc::new(AtomicUsize::new(0));
    let ty = TensorType::new(&[7], DType::F32, Layout::Linear).unwrap();
    assert!(matches!(
        Tensor::new(ty, managed(drops.clone())),
        Err(Error::Bounds)
    ));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn strided_views_do_not_expose_gaps() {
    let ty = TensorType::new(&[3, 4], DType::U8, Layout::Linear).unwrap();
    let t = Tensor::new(ty, Storage::from_bytes((0..12).collect())).unwrap();
    let v = t.transpose(0, 1).unwrap().slice(0, 1..3).unwrap();
    assert_eq!(v.ty().shape(), [2, 3]);
    assert_eq!(v.byte_strides(), Some([1, 4].as_slice()));
    assert!(v.bytes().is_none());
    assert!(matches!(v.reshape(&[6]), Err(Error::Layout)));
    assert_eq!(v.slice(1, 2..3).unwrap().bytes().unwrap(), [9, 10]);
    assert!(t.slice(0, 2..4).is_err());
    assert!(t.slice(1, 2..2).is_err());
    assert!(t.transpose(0, 2).is_err());
    assert!(t.reshape(&[5]).is_err());
}

#[test]
fn types_validate_rank_and_extent() {
    assert_eq!(
        TensorType::new(&[], DType::I32, Layout::Linear)
            .unwrap()
            .numel(),
        1
    );
    assert_eq!(
        TensorType::new(&[1, 64, 1080, 1920], DType::F16, Layout::Nchw)
            .unwrap()
            .byte_len(),
        265420800
    );
    assert_eq!(
        TensorType::new(&[1, 0], DType::I8, Layout::Linear),
        Err(Error::Shape)
    );
    assert_eq!(
        TensorType::new(&[1, 2], DType::U8, Layout::Nhwc),
        Err(Error::Shape)
    );
    assert_eq!(
        TensorType::new(&[u32::MAX; 2], DType::F32, Layout::Linear),
        Err(Error::Overflow)
    );
}

#[test]
fn erased_backend_preserves_identity_and_opaque_layout() {
    use nocebo_tensor::{DTypeCode, Device, DeviceId, DeviceType, StorageBackend, StorageKind};
    struct Foreign(Arc<AtomicUsize>);
    impl Drop for Foreign {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl StorageBackend for Foreign {
        fn device(&self) -> Device {
            Device {
                kind: DeviceType(900),
                id: Some(DeviceId(2)),
            }
        }
        fn kind(&self) -> StorageKind {
            StorageKind(100)
        }
        fn byte_len(&self) -> Option<u64> {
            None
        }
        fn supports(&self, ty: &TensorType) -> bool {
            ty.layout() == Layout(700) && ty.dtype().code() == DTypeCode(200)
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(Foreign(drops.clone()));
    let storage = Storage::from_backend(backend.clone());
    let erased = storage.backend() as &dyn std::any::Any;
    assert!(std::ptr::eq(
        erased.downcast_ref::<Foreign>().unwrap(),
        backend.as_ref()
    ));
    let ty = TensorType::new(&[4], DType::new(DTypeCode(200), 8, 1).unwrap(), Layout(700)).unwrap();
    assert!(matches!(
        Tensor::new(ty.clone(), Storage::from_bytes(vec![0; 4])),
        Err(Error::Layout)
    ));
    let t = Tensor::new(ty, storage.clone()).unwrap();
    assert_eq!(t.device(), backend.device());
    assert_eq!(t.storage().kind(), StorageKind(100));
    assert!(t.storage().shares_with(&storage));
    assert!(t.byte_strides().is_none() && t.bytes().is_none());
    assert!(matches!(t.reshape(&[2, 2]), Err(Error::Layout)));
    drop((storage, backend));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    std::thread::spawn(move || drop(t)).join().unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn vector_elements_use_all_lanes_for_offsets() {
    use nocebo_tensor::DTypeCode;
    for (bits, lanes) in [(0, 1), (4, 1), (8, 0)] {
        assert_eq!(DType::new(DTypeCode::FLOAT, bits, lanes), Err(Error::DType));
    }
    let dtype = DType::new(DTypeCode::FLOAT, 16, 4).unwrap();
    let ty = TensorType::new(&[2, 3], dtype, Layout::LINEAR).unwrap();
    assert_eq!(ty.byte_len(), 48);
    let t = Tensor::new(ty, Storage::from_bytes((0..48).collect())).unwrap();
    assert_eq!(t.byte_strides(), Some([24, 8].as_slice()));
    let row = t.slice(0, 1..2).unwrap();
    assert_eq!(row.byte_offset(), 24);
    assert_eq!(row.bytes().unwrap()[0], 24);
}
