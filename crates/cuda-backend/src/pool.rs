#![cfg_attr(not(curust_has_native_bridge), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::sync::{Condvar, Mutex};

use curust_core::{CuRustError, DType, Result};

/// Configuration for a concurrent [`StreamPool`](crate::StreamPool) and its paired
/// reusable device buffer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPoolConfig {
    /// Fixed number of non-blocking CUDA streams managed by the pool (must be >= 1).
    pub pool_size: usize,
    /// Maximum number of idle device buffers retained per `(dtype, elem_size, bucket_len)` bucket.
    pub max_cached_buffers_per_bucket: usize,
}

impl Default for StreamPoolConfig {
    fn default() -> Self {
        Self {
            pool_size: 4,
            max_cached_buffers_per_bucket: 8,
        }
    }
}

impl StreamPoolConfig {
    /// Validates the pool configuration.
    pub fn validate(&self) -> Result<()> {
        if self.pool_size == 0 {
            return Err(CuRustError::InvalidInput(
                "stream pool_size must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Snapshot statistics for [`ResourcePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamPoolStats {
    pub capacity: usize,
    pub available: usize,
    pub live_count: usize,
    pub poisoned_replacements: usize,
    pub failed_replacements: usize,
}

/// Snapshot statistics for a bucketed device buffer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferPoolStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_buffers: usize,
}

struct PoolInner<R> {
    available: VecDeque<R>,
    capacity: usize,
    live_count: usize,
    poisoned_replacements: usize,
    failed_replacements: usize,
}

type Factory<R> = Box<dyn Fn() -> Result<R> + Send + Sync>;

/// Generic fixed-size concurrent resource pool that locks **only** for queue bookkeeping,
/// never while callers execute work on a leased resource.
///
/// Poisoned resources are destroyed and replaced outside the pool mutex. If replacement
/// fails and `live_count` drops to zero, waiting callers wake cleanly with an error
/// instead of deadlocking.
pub(crate) struct ResourcePool<R> {
    inner: Mutex<PoolInner<R>>,
    condvar: Condvar,
    factory: Factory<R>,
}

impl<R> ResourcePool<R> {
    pub(crate) fn new(capacity: usize, factory: Factory<R>) -> Result<Self> {
        if capacity == 0 {
            return Err(CuRustError::InvalidInput(
                "pool capacity must be at least 1".to_owned(),
            ));
        }
        let mut available = VecDeque::with_capacity(capacity);
        for _ in 0..capacity {
            available.push_back(factory()?);
        }
        Ok(Self {
            inner: Mutex::new(PoolInner {
                available,
                capacity,
                live_count: capacity,
                poisoned_replacements: 0,
                failed_replacements: 0,
            }),
            condvar: Condvar::new(),
            factory,
        })
    }

    pub(crate) fn acquire(&self) -> Result<PoolLease<'_, R>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CuRustError::CudaRuntime("stream pool mutex poisoned".to_owned()))?;
        loop {
            if let Some(resource) = guard.available.pop_front() {
                drop(guard);
                return Ok(PoolLease {
                    pool: self,
                    resource: Some(resource),
                    poisoned: false,
                });
            }
            if guard.live_count == 0 {
                return Err(CuRustError::CudaRuntime(
                    "stream pool exhausted: all streams failed and could not be replaced"
                        .to_owned(),
                ));
            }
            guard = self
                .condvar
                .wait(guard)
                .map_err(|_| CuRustError::CudaRuntime("stream pool mutex poisoned".to_owned()))?;
        }
    }

    pub(crate) fn try_acquire(&self) -> Result<Option<PoolLease<'_, R>>> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| CuRustError::CudaRuntime("stream pool mutex poisoned".to_owned()))?;
        if let Some(resource) = guard.available.pop_front() {
            return Ok(Some(PoolLease {
                pool: self,
                resource: Some(resource),
                poisoned: false,
            }));
        }
        if guard.live_count == 0 {
            return Err(CuRustError::CudaRuntime(
                "stream pool exhausted: all streams failed and could not be replaced".to_owned(),
            ));
        }
        Ok(None)
    }

    pub(crate) fn stats(&self) -> StreamPoolStats {
        match self.inner.lock() {
            Ok(guard) => StreamPoolStats {
                capacity: guard.capacity,
                available: guard.available.len(),
                live_count: guard.live_count,
                poisoned_replacements: guard.poisoned_replacements,
                failed_replacements: guard.failed_replacements,
            },
            Err(_) => StreamPoolStats {
                capacity: 0,
                available: 0,
                live_count: 0,
                poisoned_replacements: 0,
                failed_replacements: 0,
            },
        }
    }

    fn return_resource(&self, resource: R, poisoned: bool) {
        if !poisoned {
            if let Ok(mut guard) = self.inner.lock() {
                guard.available.push_back(resource);
                self.condvar.notify_one();
            }
            return;
        }

        // Destroy broken resource and build replacement strictly OUTSIDE the pool mutex.
        drop(resource);
        let replacement = (self.factory)();
        if let Ok(mut guard) = self.inner.lock() {
            match replacement {
                Ok(fresh) => {
                    guard.poisoned_replacements += 1;
                    guard.available.push_back(fresh);
                    self.condvar.notify_one();
                }
                Err(_) => {
                    guard.failed_replacements += 1;
                    guard.live_count = guard.live_count.saturating_sub(1);
                    if guard.live_count == 0 {
                        self.condvar.notify_all();
                    } else {
                        self.condvar.notify_one();
                    }
                }
            }
        }
    }
}

/// Exclusive RAII lease for a pooled resource.
pub(crate) struct PoolLease<'a, R> {
    pool: &'a ResourcePool<R>,
    resource: Option<R>,
    poisoned: bool,
}

impl<R> PoolLease<'_, R> {
    pub(crate) fn mark_poisoned(&mut self) {
        self.poisoned = true;
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

impl<R> Deref for PoolLease<'_, R> {
    type Target = R;

    fn deref(&self) -> &Self::Target {
        self.resource
            .as_ref()
            .expect("PoolLease resource present until Drop")
    }
}

impl<R> DerefMut for PoolLease<'_, R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.resource
            .as_mut()
            .expect("PoolLease resource present until Drop")
    }
}

impl<R> Drop for PoolLease<'_, R> {
    fn drop(&mut self) {
        if let Some(res) = self.resource.take() {
            self.pool.return_resource(res, self.poisoned);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct BufferBucketKey {
    pub dtype: DType,
    pub elem_size: usize,
    pub bucket_len: usize,
}

impl BufferBucketKey {
    pub(crate) fn for_request(dtype: DType, elem_size: usize, min_len: usize) -> Self {
        let bucket_len = if min_len == 0 {
            0
        } else {
            min_len.next_power_of_two().max(64)
        };
        Self {
            dtype,
            elem_size,
            bucket_len,
        }
    }
}

struct BucketPoolInner<B> {
    buckets: HashMap<BufferBucketKey, Vec<B>>,
    max_per_bucket: usize,
    hits: u64,
    misses: u64,
}

/// Generic bucketed buffer reuse pool avoiding per-operation `cudaMalloc`/`cudaFree`.
pub(crate) struct BucketedBufferPool<B> {
    inner: Mutex<BucketPoolInner<B>>,
}

impl<B> BucketedBufferPool<B> {
    pub(crate) fn new(max_per_bucket: usize) -> Self {
        Self {
            inner: Mutex::new(BucketPoolInner {
                buckets: HashMap::new(),
                max_per_bucket,
                hits: 0,
                misses: 0,
            }),
        }
    }

    pub(crate) fn try_take(&self, key: BufferBucketKey) -> Option<B> {
        let mut guard = self.inner.lock().ok()?;
        if let Some(vec) = guard.buckets.get_mut(&key) {
            if let Some(buf) = vec.pop() {
                guard.hits += 1;
                return Some(buf);
            }
        }
        guard.misses += 1;
        None
    }

    pub(crate) fn put_back(&self, key: BufferBucketKey, buf: B) {
        let maybe_overflow = {
            let Ok(mut guard) = self.inner.lock() else {
                drop(buf);
                return;
            };
            let max = guard.max_per_bucket;
            if max == 0 {
                Some(buf)
            } else {
                let entry = guard.buckets.entry(key).or_default();
                if entry.len() < max {
                    entry.push(buf);
                    None
                } else {
                    Some(buf)
                }
            }
        };
        // Free overflow buffer strictly outside the pool mutex.
        drop(maybe_overflow);
    }

    pub(crate) fn stats(&self) -> BufferPoolStats {
        match self.inner.lock() {
            Ok(guard) => BufferPoolStats {
                hits: guard.hits,
                misses: guard.misses,
                cached_buffers: guard.buckets.values().map(Vec::len).sum(),
            },
            Err(_) => BufferPoolStats::default(),
        }
    }

    pub(crate) fn clear(&self) {
        let drained: Vec<B> = match self.inner.lock() {
            Ok(mut guard) => guard
                .buckets
                .drain()
                .flat_map(|(_, v)| v.into_iter())
                .collect(),
            Err(_) => Vec::new(),
        };
        drop(drained);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn config_rejects_zero_pool_size() {
        assert!(StreamPoolConfig::default().validate().is_ok());
        assert!(StreamPoolConfig {
            pool_size: 0,
            max_cached_buffers_per_bucket: 4,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn resource_pool_holds_no_lock_during_execution() {
        let next_id = Arc::new(AtomicUsize::new(0));
        let id_gen = Arc::clone(&next_id);
        let pool = Arc::new(
            ResourcePool::new(
                4,
                Box::new(move || Ok(id_gen.fetch_add(1, Ordering::Relaxed))),
            )
            .unwrap(),
        );
        let barrier = Arc::new(Barrier::new(4));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let pool = Arc::clone(&pool);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let lease = pool.acquire().unwrap();
                    let id = *lease;
                    // All 4 threads must reach the barrier concurrently while holding leases.
                    barrier.wait();
                    id
                })
            })
            .collect();

        let mut ids: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![0, 1, 2, 3]);
        assert_eq!(pool.stats().available, 4);
    }

    #[test]
    fn resource_pool_blocks_and_returns_under_contention() {
        let next_id = Arc::new(AtomicUsize::new(0));
        let id_gen = Arc::clone(&next_id);
        let pool = Arc::new(
            ResourcePool::new(
                2,
                Box::new(move || Ok(id_gen.fetch_add(1, Ordering::Relaxed))),
            )
            .unwrap(),
        );
        let completed = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let pool = Arc::clone(&pool);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    for _ in 0..4 {
                        let lease = pool.acquire().unwrap();
                        let _ = *lease;
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::yield_now();
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(completed.load(Ordering::Relaxed), 32);
        assert_eq!(pool.stats().available, 2);
    }

    #[test]
    fn poisoned_stream_is_replaced_outside_lock() {
        let next_id = Arc::new(AtomicUsize::new(10));
        let id_gen = Arc::clone(&next_id);
        let pool = ResourcePool::new(
            1,
            Box::new(move || Ok(id_gen.fetch_add(1, Ordering::Relaxed))),
        )
        .unwrap();

        {
            let mut lease = pool.acquire().unwrap();
            assert_eq!(*lease, 10);
            lease.mark_poisoned();
            assert!(lease.is_poisoned());
        }

        let stats = pool.stats();
        assert_eq!(stats.poisoned_replacements, 1);
        assert_eq!(stats.live_count, 1);
        let lease2 = pool.acquire().unwrap();
        assert_eq!(*lease2, 11);
        assert!(pool.try_acquire().unwrap().is_none());
        drop(lease2);
        assert!(pool.try_acquire().unwrap().is_some());
    }

    #[test]
    fn failed_replacement_wakes_waiters_without_deadlock() {
        let fail = Arc::new(AtomicBool::new(false));
        let fail_flag = Arc::clone(&fail);
        let pool = Arc::new(
            ResourcePool::new(
                1,
                Box::new(move || {
                    if fail_flag.load(Ordering::Acquire) {
                        Err(CuRustError::CudaRuntime("replacement failed".to_owned()))
                    } else {
                        Ok(1usize)
                    }
                }),
            )
            .unwrap(),
        );

        let mut lease = pool.acquire().unwrap();
        let pool_waiter = Arc::clone(&pool);
        let waiter = thread::spawn(move || pool_waiter.acquire().map(|l| *l));

        thread::yield_now();
        fail.store(true, Ordering::Release);
        lease.mark_poisoned();
        drop(lease);

        let res = waiter.join().unwrap();
        assert!(matches!(res, Err(CuRustError::CudaRuntime(_))));
        assert_eq!(pool.stats().live_count, 0);
        assert_eq!(pool.stats().failed_replacements, 1);
    }

    #[test]
    fn bucketed_buffer_pool_reuses_and_bounds_cache() {
        let pool: BucketedBufferPool<Vec<u8>> = BucketedBufferPool::new(2);
        let key = BufferBucketKey::for_request(DType::F32, 4, 100);
        assert_eq!(key.bucket_len, 128);

        for i in 0..16 {
            let buf = pool
                .try_take(key)
                .unwrap_or_else(|| vec![i as u8; key.bucket_len * 4]);
            pool.put_back(key, buf);
        }

        let stats = pool.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 15);
        assert_eq!(stats.cached_buffers, 1);

        // Overflow beyond max_per_bucket (2) is dropped, not retained.
        pool.put_back(key, vec![0u8; 512]);
        pool.put_back(key, vec![0u8; 512]);
        assert_eq!(pool.stats().cached_buffers, 2);

        pool.clear();
        assert_eq!(pool.stats().cached_buffers, 0);
    }

    #[test]
    fn resource_pool_twelve_thread_stress_with_periodic_poisoning() {
        struct TrackedResource {
            _id: usize,
            destroyed: Arc<AtomicUsize>,
        }

        impl Drop for TrackedResource {
            fn drop(&mut self) {
                self.destroyed.fetch_add(1, Ordering::Relaxed);
            }
        }

        let created = Arc::new(AtomicUsize::new(0));
        let destroyed = Arc::new(AtomicUsize::new(0));
        let created_f = Arc::clone(&created);
        let destroyed_f = Arc::clone(&destroyed);

        let pool = Arc::new(
            ResourcePool::new(
                4,
                Box::new(move || {
                    let id = created_f.fetch_add(1, Ordering::Relaxed);
                    Ok(TrackedResource {
                        _id: id,
                        destroyed: Arc::clone(&destroyed_f),
                    })
                }),
            )
            .unwrap(),
        );

        let handles: Vec<_> = (0..12)
            .map(|tid| {
                let p = Arc::clone(&pool);
                thread::spawn(move || {
                    for iter in 0..28 {
                        let mut lease = p.acquire().unwrap();
                        if (tid * 28 + iter) % 7 == 0 {
                            lease.mark_poisoned();
                        }
                        thread::yield_now();
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        let stats = pool.stats();
        let total_created = created.load(Ordering::Acquire);
        let total_destroyed = destroyed.load(Ordering::Acquire);
        assert_eq!(stats.available, 4);
        assert_eq!(stats.live_count, 4);
        assert_eq!(total_created, total_destroyed + stats.available);
        assert_eq!(stats.poisoned_replacements, (12 * 28) / 7);
        drop(pool);
        assert_eq!(
            created.load(Ordering::Acquire),
            destroyed.load(Ordering::Acquire)
        );
    }
}
