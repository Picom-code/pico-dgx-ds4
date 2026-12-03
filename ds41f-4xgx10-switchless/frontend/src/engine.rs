//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{
    read_frame, read_frame_with_reserved, Done, DoneReason, Frame, HelloEngine, Submit, Tokens,
    FLAG_IMAGES, FLAG_KEEP, HELLO_IMAGE_REUSE, VERSION,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    /// Capability bits from the active connection's T_HELLO_ENGINE (0 when disconnected or older engine).
    features: u16,
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner { path, conn: Mutex::new(Conn::default()), next_req: AtomicU64::new(1), info });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        let (req_id, rx, _) = self.submit_checked(s)?;
        Ok((req_id, rx))
    }

    /// Send a request, validating image-reuse capability under the same connection lock that writes
    /// the frame. If an image request asks for `FLAG_KEEP` against a connection that did not
    /// advertise `HELLO_IMAGE_REUSE` (e.g. after an engine rollback), it is downgraded to a one-shot
    /// request on the wire and `kept` is returned as `false`.
    pub fn submit_checked(&self, mut s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>, bool), String> {
        s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        if (s.flags & FLAG_IMAGES) != 0 && (c.features & HELLO_IMAGE_REUSE) == 0 {
            s.flags &= !FLAG_KEEP;
            s.session_id = 0;
            s.base_session_id = 0;
            s.prefix_hint = 0;
        }
        let kept = (s.flags & FLAG_KEEP) != 0;
        let req_id = s.req_id;
        c.pending.insert(req_id, Pending { tx, n_top: if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 } });
        // encoded from the request itself, which is dropped with it: a request with images carries their
        // rows (10 KiB each), and a clone here was one more copy of them
        if wtx.send(Frame::Submit(s).encode()).is_err() {
            c.pending.remove(&req_id);
            return Err("engine not connected".into());
        }
        Ok((req_id, rx, kept))
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    fn send(&self, f: Frame) {
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(f.encode());
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    c.features = 0;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
    let (ty, reserved, p) = read_frame_with_reserved(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(mut h) => {
            h.features = reserved;
            h
        }
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    {
        let mut c = inner.conn.lock().unwrap();
        c.tx = Some(tx);
        c.features = hello.features;
    }
    inner.info.send_replace(Some(hello));
    let writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    let result = loop {
        let (ty, p) = match read_frame(&mut rd).await {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::Tokens(t)) => {
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(d)) => {
                let p = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                if let Some(p) = p {
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    result
}
