//! Self-contained versioned C-ABI for exporting the scheduler response ring
//! across extension libraries without depending on any external framework crate.
//!
//! Only plain `#[repr(C)]` pointers, borrowed byte slices, and an opaque
//! context cross the boundary. Every submission invokes its terminal callback
//! exactly once after actual bounded-ring acceptance or error.

use std::ffi::{c_void, CStr};
use std::sync::{Arc, OnceLock};

use crate::message::{
    finish_reason::FinishReason,
    response::{frame_control_result, frame_decode_batch_cols, BatchHeader},
};
use crate::tokenizer_manager::channel::FromSchedulerTx;

pub const CAPSULE_NAME: &CStr = c"sglang.ring_sender.v1";
pub const ABI_VERSION: u32 = 1;
pub const KIND_CONTROL: u32 = 1;
pub const KIND_GENERATION: u32 = 2;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RingBytes {
    pub data: *const u8,
    pub len: usize,
}

impl RingBytes {
    fn from_slice(slice: &[u8]) -> Self {
        Self {
            data: slice.as_ptr(),
            len: slice.len(),
        }
    }

    unsafe fn copy_vec(self) -> Result<Vec<u8>, String> {
        if self.len > MAX_FRAME_BYTES || (self.len != 0 && self.data.is_null()) {
            return Err("invalid ring sender byte slice".into());
        }
        if self.len == 0 {
            return Ok(Vec::new());
        }
        Ok(unsafe { std::slice::from_raw_parts(self.data, self.len) }.to_vec())
    }
}

pub type RingReplyFn = unsafe extern "C" fn(ctx: *mut c_void, status: u32, msg: RingBytes);
pub type RingRetainFn = unsafe extern "C" fn(ctx: *const c_void);
pub type RingReleaseFn = unsafe extern "C" fn(ctx: *const c_void);
pub type RingSubmitFn = unsafe extern "C" fn(
    ctx: *const c_void,
    rid: RingBytes,
    payload: RingBytes,
    reply: RingReplyFn,
    reply_ctx: *mut c_void,
);

#[repr(C)]
pub struct RingSenderV1 {
    pub version: u32,
    pub size: u32,
    pub pid: u32,
    pub kind: u32,
    pub context: *const c_void,
    pub retain: RingRetainFn,
    pub release: RingReleaseFn,
    pub submit: RingSubmitFn,
}

unsafe impl Send for RingSenderV1 {}
unsafe impl Sync for RingSenderV1 {}

impl Drop for RingSenderV1 {
    fn drop(&mut self) {
        unsafe { (self.release)(self.context) };
    }
}

struct Host {
    pid: u32,
    kind: u32,
    tx: FromSchedulerTx,
}

struct ReplyGuard {
    reply: RingReplyFn,
    ctx: *mut c_void,
    sent: bool,
}

unsafe impl Send for ReplyGuard {}

impl ReplyGuard {
    fn send(mut self, status: u32, message: &[u8]) {
        self.sent = true;
        unsafe { (self.reply)(self.ctx, status, RingBytes::from_slice(message)) };
    }
}

impl Drop for ReplyGuard {
    fn drop(&mut self) {
        if !self.sent {
            unsafe {
                (self.reply)(
                    self.ctx,
                    1,
                    RingBytes::from_slice(b"ring sender operation stopped before completion"),
                );
            }
        }
    }
}

fn async_runtime_handle() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("sglang-ring-sender")
            .enable_all()
            .build()
            .expect("build sglang ring sender tokio runtime")
    })
}

fn build_control_frame(rid_bytes: &[u8], body: &[u8]) -> Result<bytes::Bytes, String> {
    let rid = std::str::from_utf8(rid_bytes).map_err(|e| format!("invalid control rid: {e}"))?;
    if rid.is_empty() {
        return Err("ring control response has no original rid".into());
    }
    Ok(frame_control_result(rid, body))
}

fn build_generation_failure_frame(rid_bytes: &[u8], body: &[u8]) -> Result<bytes::Bytes, String> {
    let rid =
        std::str::from_utf8(rid_bytes).map_err(|e| format!("invalid generation rid: {e}"))?;
    if rid.is_empty() {
        return Err("generation ring original rid missing".into());
    }
    let mut input = std::io::Cursor::new(body);
    let reason: FinishReason =
        serde::Deserialize::deserialize(&mut rmp_serde::Deserializer::new(&mut input))
            .map_err(|e| format!("decode generation finish reason: {e}"))?;
    if input.position() != body.len() as u64
        || reason.kind_name() != Some("abort")
        || !reason
            .abort_status()
            .is_some_and(|(status, _)| (400..=599).contains(&status))
    {
        return Err("generation ring requires exact terminal failure reason".into());
    }
    let header = BatchHeader {
        rids: vec![rid.to_owned()],
        finish_reasons: vec![Some(reason)],
        prompt_tokens: vec![0],
        tok_lens: vec![0],
        cached_tokens: vec![0],
        reasoning_tokens: vec![0],
        ..Default::default()
    };
    let header = rmp_serde::to_vec(&header).map_err(|e| format!("encode batch header: {e}"))?;
    Ok(frame_decode_batch_cols(&header, &[]))
}

unsafe extern "C" fn retain_host(context: *const c_void) {
    unsafe { Arc::increment_strong_count(context.cast::<Host>()) };
}

unsafe extern "C" fn release_host(context: *const c_void) {
    if unsafe { &*context.cast::<Host>() }.pid != std::process::id() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(unsafe { Arc::from_raw(context.cast::<Host>()) });
    }));
}

unsafe extern "C" fn submit_host(
    context: *const c_void,
    rid: RingBytes,
    payload: RingBytes,
    reply: RingReplyFn,
    reply_ctx: *mut c_void,
) {
    let guard = ReplyGuard {
        reply,
        ctx: reply_ctx,
        sent: false,
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let host = unsafe { &*context.cast::<Host>() };
        if host.pid != std::process::id() {
            guard.send(1, b"ring sender inherited across fork");
            return;
        }
        let rid_vec = match unsafe { rid.copy_vec() } {
            Ok(v) => v,
            Err(e) => {
                guard.send(1, e.as_bytes());
                return;
            }
        };
        let payload_vec = match unsafe { payload.copy_vec() } {
            Ok(v) => v,
            Err(e) => {
                guard.send(1, e.as_bytes());
                return;
            }
        };
        let frame = match host.kind {
            KIND_CONTROL => build_control_frame(&rid_vec, &payload_vec),
            KIND_GENERATION => build_generation_failure_frame(&rid_vec, &payload_vec),
            _ => Err("unsupported ring sender kind".into()),
        };
        let frame = match frame {
            Ok(f) => f,
            Err(e) => {
                guard.send(1, e.as_bytes());
                return;
            }
        };
        match host.tx.try_push(frame) {
            Ok(()) => guard.send(0, &[]),
            Err(None) => guard.send(1, b"Rust response ring is shut down"),
            Err(Some(pending)) => {
                let tx = host.tx.clone();
                let fut = async move {
                    match tx.push_async(pending).await {
                        Ok(()) => guard.send(0, &[]),
                        Err(e) => guard.send(1, e.as_bytes()),
                    }
                };
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(fut);
                } else {
                    async_runtime_handle().spawn(fut);
                }
            }
        }
    }));
}

fn export(kind: u32, tx: FromSchedulerTx) -> RingSenderV1 {
    let pid = std::process::id();
    let host = Arc::new(Host { pid, kind, tx });
    RingSenderV1 {
        version: ABI_VERSION,
        size: std::mem::size_of::<RingSenderV1>() as u32,
        pid,
        kind,
        context: Arc::into_raw(host).cast(),
        retain: retain_host,
        release: release_host,
        submit: submit_host,
    }
}

pub(crate) fn export_control(tx: FromSchedulerTx) -> RingSenderV1 {
    export(KIND_CONTROL, tx)
}

pub(crate) fn export_generation(tx: FromSchedulerTx) -> RingSenderV1 {
    export(KIND_GENERATION, tx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    unsafe extern "C" fn collect_reply(ctx: *mut c_void, status: u32, msg: RingBytes) {
        let tx = unsafe { Box::from_raw(ctx.cast::<mpsc::Sender<(u32, String)>>()) };
        let text = if msg.len == 0 || msg.data.is_null() {
            String::new()
        } else {
            String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(msg.data, msg.len) })
                .into_owned()
        };
        let _ = tx.send((status, text));
    }

    fn submit_and_recv(
        sender: &RingSenderV1,
        rid: &[u8],
        payload: &[u8],
    ) -> mpsc::Receiver<(u32, String)> {
        let (tx, rx) = mpsc::channel();
        let boxed = Box::into_raw(Box::new(tx)).cast::<c_void>();
        unsafe {
            (sender.submit)(
                sender.context,
                RingBytes::from_slice(rid),
                RingBytes::from_slice(payload),
                collect_reply,
                boxed,
            );
        }
        rx
    }

    #[test]
    fn control_ring_respects_backpressure_and_disconnect() {
        let (tx, rx) = crate::tokenizer_manager::channel::from_scheduler(1);
        assert!(tx.push(bytes::Bytes::from_static(b"occupied")));
        let sender = export_control(tx);
        assert_eq!(sender.kind, KIND_CONTROL);

        let reply_rx = submit_and_recv(&sender, b"original", &[0x80]);
        assert!(reply_rx.recv_timeout(Duration::from_millis(20)).is_err());

        assert_eq!(rx.receiver().try_recv().unwrap().as_ref(), b"occupied");
        let (status, msg) = reply_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(status, 0, "unexpected failure: {msg}");
        assert_eq!(
            rx.receiver().try_recv().unwrap(),
            frame_control_result("original", &[0x80])
        );

        drop(rx);
        let reply_rx = submit_and_recv(&sender, b"original", &[0x80]);
        let (status, msg) = reply_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_ne!(status, 0);
        assert!(msg.contains("shut down"));
    }

    #[test]
    fn generation_ring_validates_abort_reason_and_backpressure() {
        let (tx, rx) = crate::tokenizer_manager::channel::from_scheduler(1);
        assert!(tx.push(bytes::Bytes::from_static(b"occupied")));
        let sender = export_generation(tx);
        assert_eq!(sender.kind, KIND_GENERATION);

        let valid_reason = rmp_serde::to_vec_named(&serde_json::json!({
            "type": "abort", "status_code": 499, "message": "cancelled", "err_type": null
        }))
        .unwrap();
        let reply_rx = submit_and_recv(&sender, b"original", &valid_reason);
        assert!(reply_rx.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(rx.receiver().try_recv().unwrap().as_ref(), b"occupied");
        let (status, msg) = reply_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(status, 0, "unexpected failure: {msg}");
        assert_eq!(
            rx.receiver().try_recv().unwrap(),
            build_generation_failure_frame(b"original", &valid_reason).unwrap()
        );

        for invalid in [
            serde_json::json!({"type": "length", "length": 0}),
            serde_json::json!({"type": "abort", "status_code": 200}),
        ] {
            let body = rmp_serde::to_vec_named(&invalid).unwrap();
            let reply_rx = submit_and_recv(&sender, b"r", &body);
            let (status, _) = reply_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_ne!(status, 0);
        }
    }
}
