//! Vision (docs/vision.md): the image encoder's client. The encoder (tools/vision/vision_encoder.py, the
//! checkpoint's own ViT + aligner) turns each image record of a request into its span's rows: bf16
//! [rows][5120] for `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]`. The prompt's
//! placeholder ids are expanded into that many image ids, and the rows go to the engine with the SUBMIT
//! (protocol FLAG_IMAGES). Text requests never come here.
//!
//! Wire format (TCP, loopback): request u32 len + JSON {"images": [record, ...]}; reply u32 len + JSON
//! {"ok", "error", "images": [{"rows", "hash", "grid", "ms", "bytes"}]}, then u64 len + the rows.
//! The request also carries "max_rows", the cap on the rows of all its images together, so that an
//! encoder that knows it stops early; the reply's JSON is checked against the cap here before any of
//! the rows are read.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// `<｜deepseek_image｜>`: the placeholder the chat encoding writes, and the id of every span position.
pub const IMAGE_TOKEN_ID: u32 = 129264;
pub const IMAGE_DIM: usize = 5120;
/// The encoder's JSON reply for images is a few hundred bytes per image.
const MAX_HEADER: usize = 16 << 20;
pub const MAX_IMAGES: usize = 100;
pub const MAX_IMAGE_ROWS: usize = 1100;
/// The default cap on the rows (image tokens) of all the images of one request (--max-image-rows).
/// Memory follows rows, not the number of images: a row is 10 KiB here (bf16 x 5120) and again in the
/// engine, so 100 full-size images (994 rows each) are ~1 GB per copy. 40,000 rows is what 100 images
/// of ~380 rows, or 40 full-size ones, take.
pub const DEFAULT_MAX_IMAGE_ROWS: usize = 40_000;
/// What the engine's frame limit has room for; --max-image-rows cannot be raised past it.
pub const MAX_TOTAL_IMAGE_ROWS: usize = MAX_IMAGES * MAX_IMAGE_ROWS;

/// The default for --max-image-rows-in-flight: two requests at the default request cap.
pub const DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT: usize = 2 * DEFAULT_MAX_IMAGE_ROWS;

/// The most rows `n_images` images can take, before the encoder has said what they do take:
/// MAX_IMAGE_ROWS each, and no more than the request cap (over it the request is refused anyway).
pub fn rows_estimate(n_images: usize, max_rows: usize) -> usize {
    (n_images * MAX_IMAGE_ROWS).min(max_rows.min(MAX_TOTAL_IMAGE_ROWS))
}

/// The rows held by the image requests in flight, against a limit (server.rs `hold_image_rows`).
#[derive(Debug)]
pub struct RowsInFlight {
    max: usize,
    held: std::sync::Mutex<usize>,
}

/// One request's share of the rows in flight; dropping it gives the rows back.
#[derive(Debug)]
pub struct RowsHeld {
    budget: std::sync::Arc<RowsInFlight>,
    rows: std::sync::Mutex<usize>,
}

impl RowsInFlight {
    pub fn new(max: usize) -> std::sync::Arc<RowsInFlight> {
        std::sync::Arc::new(RowsInFlight { max, held: std::sync::Mutex::new(0) })
    }

    pub fn max(&self) -> usize {
        self.max
    }

    pub fn in_flight(&self) -> usize {
        *self.held.lock().unwrap()
    }

    /// Hold `rows` if they fit under the limit with what is held already; otherwise the rows in flight.
    pub fn reserve(self: &std::sync::Arc<Self>, rows: usize) -> Result<RowsHeld, usize> {
        let mut held = self.held.lock().unwrap();
        if *held + rows > self.max {
            return Err(*held);
        }
        *held += rows;
        Ok(RowsHeld { budget: self.clone(), rows: std::sync::Mutex::new(rows) })
    }
}

impl RowsHeld {
    pub fn rows(&self) -> usize {
        *self.rows.lock().unwrap()
    }

    /// Hold `rows` from now on, when that is less than what is held (it never grows: growing could
    /// pass the limit).
    pub fn shrink_to(&self, rows: usize) {
        let mut mine = self.rows.lock().unwrap();
        if rows < *mine {
            *self.budget.held.lock().unwrap() -= *mine - rows;
            *mine = rows;
        }
    }
}

impl Drop for RowsHeld {
    fn drop(&mut self) {
        let mine = *self.rows.lock().unwrap();
        *self.budget.held.lock().unwrap() -= mine;
    }
}

#[derive(Debug, Clone)]
pub struct Encoded {
    /// rows per image, in prompt order
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    /// The SUBMIT's image part, as `payload` completes it: room for the span table (u32 n and 16 bytes
    /// per image), then every image's rows, bf16 little-endian, in order. The rows are read from the
    /// encoder straight into their place here, so the front-end holds them once, not once as the reply
    /// and again as the SUBMIT's part.
    pub data: Vec<u8>,
    pub ms: f64,
}

/// A loopback encoder RPC whose answer is its JSON header: video expansion (video.rs), which returns
/// frame records and no binary data. Image rows go through `encode`, which checks the header against
/// the row cap before it reads them.
pub(crate) async fn exchange(addr: &str, body: &Value, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
    let body = body.to_string().into_bytes();
    if body.len() > 256 << 20 {
        return Err("media request exceeds 256 MiB".into());
    }
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| e.to_string())?;
        s.write_all(&body).await.map_err(|e| e.to_string())?;
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > 128 << 20 {
            return Err("image encoder: JSON reply too large".into());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        let n = u64::from_le_bytes(n8) as usize;
        if n > max_data {
            return Err("image encoder: reply too large".to_string());
        }
        let mut data = vec![0u8; n];
        s.read_exact(&mut data).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((h, data))
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?
}

/// Whether an error of `encode` is the request's fault (answered 400) rather than the encoder's (503).
pub fn is_request_error(e: &str) -> bool {
    e.starts_with("cannot read") || e.starts_with("at most ")
}

fn too_many_rows(max_rows: usize, total: usize) -> String {
    // video frames are images by now (video.rs): they count like any other
    format!("at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {total}")
}

/// The rows and hash of each image from the encoder's reply header, checked against the request and the
/// cap on its rows in total. Nothing of the rows themselves has been read or allocated at this point.
fn spans(h: &Value, n_records: usize, max_rows: usize, cached_rows: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
        // an encoder that knows the cap stops at the image that crosses it
        if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
            return Err(e.to_string());
        }
        return Err(format!("cannot read the image: {e}"));
    }
    let imgs = h.get("images").and_then(Value::as_array).ok_or("image encoder: no images in its reply")?;
    if imgs.len() != n_records {
        return Err("image encoder: wrong number of images".into());
    }
    let mut rows = Vec::new();
    let mut hashes = Vec::new();
    for i in imgs {
        let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
        if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
            return Err("image encoder: bad span".into());
        }
        let hash = i.get("hash").and_then(Value::as_u64).ok_or("image encoder: missing image hash")?;
        rows.push(r as u32);
        hashes.push(hash);
    }
    let total: usize = cached_rows + rows.iter().map(|&r| r as usize).sum::<usize>();
    if total > max_rows {
        return Err(too_many_rows(max_rows, total));
    }
    Ok((rows, hashes))
}

#[derive(Debug, Clone)]
struct EncoderMeta {
    max_rows: usize,
    max_images: usize,
    instance_id: String,
}

/// The images' rows from the encoder. `max_rows` caps the rows of all the images together: over it the
/// request is refused (an error that `is_request_error`) before any row is read from the encoder.
pub async fn encode(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    let (enc, _) = encode_with_limits(addr, records, timeout, max_rows, 0, 0, None).await.map_err(|(e, _)| e)?;
    Ok(enc)
}

async fn encode_with_limits<T: serde::Serialize>(
    addr: &str,
    records: &[T],
    timeout: Duration,
    max_rows: usize,
    cached_images: usize,
    cached_rows: usize,
    instance_id: Option<&str>,
) -> Result<(Encoded, Option<EncoderMeta>), (String, Option<EncoderMeta>)> {
    if cached_images + records.len() > MAX_IMAGES {
        return Err((format!("at most {MAX_IMAGES} images per request"), None));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr)
            .await
            .map_err(|e| (format!("the image encoder is not reachable: {e}"), None))?;
        // serialised from the records where they are (no copy of them first), and freed once sent:
        // inline images are megabytes each, and the wait for the encoder is the long part
        let body = EncodeRequest { images: records, max_rows, cached_images, cached_rows, instance_id }
            .to_bytes()
            .map_err(|e| (e, None))?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| (e.to_string(), None))?;
        s.write_all(&body).await.map_err(|e| (e.to_string(), None))?;
        drop(body);
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| (format!("image encoder: {e}"), None))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > MAX_HEADER {
            return Err(("image encoder: JSON reply too large".to_string(), None));
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| (format!("image encoder: {e}"), None))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| (format!("image encoder: {e}"), None))?;
        let enc_max_rows = h.get("max_rows").and_then(Value::as_u64).filter(|&v| v > 0).map(|v| v as usize);
        let enc_max_images = h.get("max_images").and_then(Value::as_u64).filter(|&v| v > 0).map(|v| v as usize);
        let instance_id = h.get("instance_id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        let meta = match (enc_max_rows, enc_max_images, instance_id) {
            (Some(max_rows), Some(max_images), Some(instance_id)) => Some(EncoderMeta { max_rows, max_images, instance_id }),
            _ => None,
        };
        // the spans, and the cap on their rows, before the rows: a refused request reads and allocates none
        let (rows, hashes) = spans(&h, records.len(), max_rows, cached_rows).map_err(|e| (e, meta.clone()))?;
        let total: usize = rows.iter().map(|&r| r as usize).sum();
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| (format!("image encoder: {e}"), None))?;
        if u64::from_le_bytes(n8) != (total * IMAGE_DIM * 2) as u64 {
            return Err(("image encoder: the rows do not match the spans".to_string(), None));
        }
        let table = span_table_len(rows.len());
        let mut data = vec![0u8; table + total * IMAGE_DIM * 2];
        s.read_exact(&mut data[table..]).await.map_err(|e| (format!("image encoder: {e}"), None))?;
        Ok::<_, (String, Option<EncoderMeta>)>((rows, hashes, data, meta))
    };
    let (rows, hashes, data, meta) = tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| ("the image encoder timed out".to_string(), None))??;
    Ok((Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3 }, meta))
}


/// Streaming pure-Rust FIPS 180-4 SHA-256 (zero external crates, zero heap copies) for
/// content-keying inline images directly from their borrowed slices.
struct Sha256 {
    h: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hv, x) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(x);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                Self::compress(&mut self.h, &self.block);
                self.block_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            Self::compress(&mut self.h, chunk);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.block[..rem.len()].copy_from_slice(rem);
            self.block_len = rem.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            Self::compress(&mut self.h, &self.block);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.h, &self.block);
        let mut out = [0u8; 32];
        for (i, &v) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut s = Sha256::new();
    for p in parts {
        s.update(p);
    }
    s.finalize()
}

#[cfg(test)]
fn sha256(data: &[u8]) -> [u8; 32] {
    sha256_parts(&[data])
}

/// Content key for unambiguous single-source inline image records (`data:` URL or inline base64).
/// Domain-separated by source kind (`U:` for `data:` URL vs `D:` for bare base64 `data`/`source.data`)
/// so identical strings in different fields never alias. Remote `http(s)` URLs and records carrying
/// multiple source fields (`url` + `data`, `source` + top-level, etc.) return `None`.
fn inline_cache_key(rec: &Value) -> Option<[u8; 32]> {
    let url = rec.get("url").filter(|v| !v.is_null());
    let data = rec.get("data").filter(|v| !v.is_null());
    let source = rec.get("source").filter(|v| !v.is_null());
    let n_sources = url.is_some() as u8 + data.is_some() as u8 + source.is_some() as u8;
    if n_sources != 1 {
        return None;
    }
    if let Some(u) = url.and_then(Value::as_str) {
        return if u.starts_with("data:") { Some(sha256_parts(&[b"U:", u.as_bytes()])) } else { None };
    }
    if let Some(d) = data.and_then(Value::as_str) {
        return Some(sha256_parts(&[b"D:", d.as_bytes()]));
    }
    if let Some(src) = source {
        if src.get("url").filter(|v| !v.is_null()).is_some() {
            return None;
        }
        if let Some(d) = src.get("data").and_then(Value::as_str) {
            return Some(sha256_parts(&[b"D:", d.as_bytes()]));
        }
    }
    None
}

#[derive(Clone)]
struct CachedImage {
    rows: u32,
    hash: u64,
    bytes: Arc<Vec<u8>>,
}

struct ImageCacheInner {
    map: HashMap<[u8; 32], (CachedImage, u64)>,
    bytes: usize,
    max_bytes: usize,
    clock: u64,
    /// Startup instance ID of the live encoder process whose embeddings are currently cached.
    /// When the encoder restarts (new instance_id) or rolls back (None), cached entries are flushed
    /// so new per-image limits (e.g. --max-bytes) and weights take effect immediately.
    encoder_instance_id: Option<String>,
}

/// Bounded in-memory LRU cache of encoded image embedding rows inside `dsfront`.
pub struct ImageCache {
    inner: Mutex<ImageCacheInner>,
}

impl ImageCache {
    pub fn new(max_bytes: usize) -> Self {
        ImageCache {
            inner: Mutex::new(ImageCacheInner {
                map: HashMap::new(),
                bytes: 0,
                max_bytes,
                clock: 0,
                encoder_instance_id: None,
            }),
        }
    }

    pub fn from_env() -> Self {
        let mb: usize = std::env::var("DSGB10_VISION_CACHE_MB").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
        Self::new(mb << 20)
    }

    fn max_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_bytes
    }

    fn instance_id(&self) -> Option<String> {
        self.inner.lock().unwrap().encoder_instance_id.clone()
    }

    /// Sync cached state with the live encoder's `instance_id`. Returns `true` if the encoder is
    /// the same live instance; otherwise clears all cached embeddings and records the new instance.
    fn sync_instance(&self, instance_id: Option<&str>) -> bool {
        let mut g = self.inner.lock().unwrap();
        if let Some(id) = instance_id {
            if g.encoder_instance_id.as_deref() == Some(id) {
                return true;
            }
            g.map.clear();
            g.bytes = 0;
            g.encoder_instance_id = Some(id.to_string());
            false
        } else {
            g.map.clear();
            g.bytes = 0;
            g.encoder_instance_id = None;
            false
        }
    }

    fn get_for_instance(&self, expected: &str, key: &[u8; 32]) -> Option<CachedImage> {
        let mut g = self.inner.lock().unwrap();
        if g.encoder_instance_id.as_deref() != Some(expected) {
            return None;
        }
        g.clock += 1;
        let c = g.clock;
        let entry = g.map.get_mut(key)?;
        entry.1 = c;
        Some(entry.0.clone())
    }

    fn put_for_instance(&self, instance_id: &str, key: [u8; 32], img: CachedImage) {
        let mut g = self.inner.lock().unwrap();
        if g.encoder_instance_id.as_deref() != Some(instance_id) {
            return;
        }
        let sz = img.bytes.len();
        if g.max_bytes == 0 || sz > g.max_bytes {
            return;
        }
        if let Some((old, _)) = g.map.remove(&key) {
            g.bytes -= old.bytes.len();
        }
        while !g.map.is_empty() && g.bytes + sz > g.max_bytes {
            let victim = *g.map.iter().min_by_key(|(_, (_, t))| *t).unwrap().0;
            if let Some((old, _)) = g.map.remove(&victim) {
                g.bytes -= old.bytes.len();
            }
        }
        g.clock += 1;
        let c = g.clock;
        g.bytes += sz;
        g.map.insert(key, (img, c));
    }
}

/// Cap concurrent inline-image SHA-256 passes running off the Tokio async reactor.
static HASH_SEM: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

async fn compute_inline_keys(records: &[Value]) -> Vec<Option<[u8; 32]>> {
    let _permit = HASH_SEM.acquire().await.unwrap();
    let compute = || records.iter().map(inline_cache_key).collect();
    if tokio::runtime::Handle::current().runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
        tokio::task::block_in_place(compute)
    } else {
        compute()
    }
}

/// Encode `records` using `cache` for inline images, calling the vision encoder only for misses
/// (and a lightweight limit check when every image hits, so the live encoder always enforces its
/// current `max_images`/`max_rows` caps before running the ViT or serving cache hits). When the
/// encoder restarts (new `instance_id`) or lacks live limit metadata (legacy encoder), cached
/// entries are invalidated and the full request is sent so all encoder limits (`--max-bytes`,
/// `--max-rows`, `--max-images`) are revalidated. Borrows miss records without cloning, copies
/// misses directly from the encoder reply into the payload before allocating cache entries, and
/// reuses the reply buffer on the full-request path. Returns `(Encoded, cache_hits, embedding_hashed)`,
/// where `embedding_hashed` is `true` only when the live encoder confirmed embedding-based span hashes.
pub async fn encode_cached(
    cache: &ImageCache,
    addr: &str,
    records: &[Value],
    timeout: Duration,
    max_rows: usize,
) -> Result<(Encoded, usize, bool), String> {
    if records.is_empty() || records.len() > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    let dsfront_max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let cache_max_bytes = cache.max_bytes();
    let cache_enabled = cache_max_bytes > 0;
    let t0 = Instant::now();
    let keys = if cache_enabled { compute_inline_keys(records).await } else { vec![None; records.len()] };
    let expected_instance = cache.instance_id();
    let mut slots: Vec<Option<CachedImage>> = Vec::with_capacity(records.len());
    let mut miss_recs: Vec<&Value> = Vec::new();
    let mut cached_rows: usize = 0;
    let mut hits: usize = 0;

    for (rec, &key) in records.iter().zip(keys.iter()) {
        if let (Some(expected), Some(k)) = (expected_instance.as_deref(), key) {
            if let Some(hit) = cache.get_for_instance(expected, &k) {
                cached_rows += hit.rows as usize;
                slots.push(Some(hit));
                hits += 1;
                continue;
            }
        }
        slots.push(None);
        miss_recs.push(rec);
    }

    // Try the partial/all-hit path only when we have a known live encoder instance_id and cached
    // row counts fit under dsfront's cap. If cached counts would exceed dsfront's cap (e.g. a
    // restarted encoder now produces fewer rows per image), skip directly to the full-request path
    // so the live encoder confirms its generation and row counts before anything is rejected.
    let fits_local_rows = cached_rows <= dsfront_max_rows && (miss_recs.is_empty() || cached_rows < dsfront_max_rows);
    if hits > 0 && fits_local_rows {
        if let Some(expected) = expected_instance {
            match encode_with_limits(addr, &miss_recs, timeout, dsfront_max_rows, hits, cached_rows, Some(expected.as_str())).await {
                Ok((miss_enc, Some(meta))) if meta.instance_id == expected => {
                    if records.len() > MAX_IMAGES.min(meta.max_images) {
                        return Err(format!("at most {} images per request", MAX_IMAGES.min(meta.max_images)));
                    }
                    let eff_max_rows = dsfront_max_rows.min(meta.max_rows);
                    let miss_rows_sum: usize = miss_enc.rows.iter().map(|&r| r as usize).sum();
                    let total_rows = cached_rows + miss_rows_sum;
                    if total_rows > eff_max_rows {
                        return Err(too_many_rows(eff_max_rows, total_rows));
                    }
                    let n = records.len();
                    let mut rows = Vec::with_capacity(n);
                    let mut hashes = Vec::with_capacity(n);
                    let table = span_table_len(n);
                    let mut data = vec![0u8; table + total_rows * IMAGE_DIM * 2];
                    let mut at = table;
                    let mut miss_i = 0usize;
                    let mut miss_off = span_table_len(miss_enc.rows.len());
                    let mut to_cache: Vec<([u8; 32], u32, u64, usize, usize)> = Vec::new();
                    for i in 0..n {
                        if let Some(ci) = slots[i].take() {
                            let len = ci.bytes.len();
                            rows.push(ci.rows);
                            hashes.push(ci.hash);
                            data[at..at + len].copy_from_slice(&ci.bytes);
                            at += len;
                        } else {
                            let r = miss_enc.rows[miss_i];
                            let h = miss_enc.hashes[miss_i];
                            let len = r as usize * IMAGE_DIM * 2;
                            rows.push(r);
                            hashes.push(h);
                            data[at..at + len].copy_from_slice(&miss_enc.data[miss_off..miss_off + len]);
                            if cache_enabled && len <= cache_max_bytes {
                                if let Some(k) = keys[i] {
                                    to_cache.push((k, r, h, at, len));
                                }
                            }
                            miss_off += len;
                            miss_i += 1;
                            at += len;
                        }
                    }
                    // Free the encoder reply buffer before allocating per-entry cache buffers so
                    // partial hits never hold three copies of the miss embeddings at once.
                    drop(miss_enc);
                    for (k, r, h, off, len) in to_cache {
                        let bytes = Arc::new(data[off..off + len].to_vec());
                        cache.put_for_instance(&expected, k, CachedImage { rows: r, hash: h, bytes });
                    }
                    return Ok((Encoded { rows, hashes, data, ms: t0.elapsed().as_secs_f64() * 1e3 }, hits, true));
                }
                Ok((_, Some(meta))) => {
                    // Encoder restarted: flush stale cache entries and revalidate the full request.
                    cache.sync_instance(Some(&meta.instance_id));
                }
                Ok((_, None)) => {
                    // Encoder rolled back to a legacy version without live limit metadata.
                    cache.sync_instance(None);
                }
                Err((e, Some(meta))) if meta.instance_id == expected => return Err(e),
                Err((_, Some(meta))) => {
                    // Encoder restarted and rejected based on stale counts: flush & send full request.
                    cache.sync_instance(Some(&meta.instance_id));
                }
                Err((e, None)) => {
                    if !is_request_error(&e) {
                        // Transport/timeout failure: keep existing cache warm; if the encoder did
                        // restart, the next request's instance_id check will flush it cleanly.
                        return Err(e);
                    }
                    // Request error without limit metadata (legacy encoder): flush & resend full.
                    cache.sync_instance(None);
                }
            }
        }
    }

    // Release any cached embedding references before fetching a full replacement so stale rows
    // do not stay resident alongside the new encoder reply.
    drop(slots);

    // Zero-copy full-request path (cold cache, all-URL requests, cache disabled, encoder restart, or legacy encoder).
    let (enc, meta) = match encode_with_limits(addr, records, timeout, dsfront_max_rows, 0, 0, None).await {
        Ok(v) => v,
        Err((e, meta)) => {
            if is_request_error(&e) {
                cache.sync_instance(meta.as_ref().map(|m| m.instance_id.as_str()));
            }
            return Err(e);
        }
    };
    let live_instance = meta.as_ref().map(|m| m.instance_id.as_str());
    cache.sync_instance(live_instance);
    if let Some(inst) = live_instance {
        if cache_enabled {
            let mut off = span_table_len(enc.rows.len());
            for (i, (&r, &h)) in enc.rows.iter().zip(enc.hashes.iter()).enumerate() {
                let nbytes = r as usize * IMAGE_DIM * 2;
                if nbytes <= cache_max_bytes {
                    if let Some(k) = keys[i] {
                        let bytes = Arc::new(enc.data[off..off + nbytes].to_vec());
                        cache.put_for_instance(inst, k, CachedImage { rows: r, hash: h, bytes });
                    }
                }
                off += nbytes;
            }
        }
    }
    Ok((enc, 0, live_instance.is_some()))
}

/// The prompt's ids with each placeholder expanded into its image's span, and the spans' starts.
pub fn expand(ids: &[u32], rows: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let extra: usize = rows.iter().map(|&r| r as usize - 1).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut starts = Vec::with_capacity(rows.len());
    let mut k = 0;
    for &t in ids {
        if t == IMAGE_TOKEN_ID {
            starts.push(out.len() as u32);
            out.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(rows[k] as usize));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, starts))
}

/// The bytes of the SUBMIT's span table for n images: u32 n, then {u32 start, u32 rows, u64 hash} each.
fn span_table_len(n: usize) -> usize {
    4 + 16 * n
}

/// The SUBMIT's image part (after prompt[]): u32 n, {u32 start, u32 rows, u64 hash} per image, the rows.
/// The rows are already in place in `e.data`; this writes the table in front of them and hands the
/// buffer over, without copying the rows.
pub fn payload(starts: &[u32], e: Encoded) -> Vec<u8> {
    assert_eq!(starts.len(), e.rows.len(), "one span per image");
    let mut v = e.data;
    let table = &mut v[..span_table_len(starts.len())];
    table[..4].copy_from_slice(&(starts.len() as u32).to_le_bytes());
    for i in 0..starts.len() {
        let at = 4 + 16 * i;
        table[at..at + 4].copy_from_slice(&starts[i].to_le_bytes());
        table[at + 4..at + 8].copy_from_slice(&e.rows[i].to_le_bytes());
        table[at + 8..at + 16].copy_from_slice(&e.hashes[i].to_le_bytes());
    }
    v
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// The encoder's request, serialised from the image records in place.
#[derive(serde::Serialize)]
struct EncodeRequest<'a, T: serde::Serialize> {
    images: &'a [T],
    max_rows: usize,
    #[serde(skip_serializing_if = "is_zero")]
    cached_images: usize,
    #[serde(skip_serializing_if = "is_zero")]
    cached_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    instance_id: Option<&'a str>,
}

impl<T: serde::Serialize> EncodeRequest<'_, T> {
    /// The request's JSON in a buffer of exactly its size: measured first, so that megabytes of inline
    /// images are not also held in the slack of a buffer grown by doubling.
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        struct Count(usize);
        impl std::io::Write for Count {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0 += b.len();
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut n = Count(0);
        serde_json::to_writer(&mut n, self).map_err(|e| e.to_string())?;
        let mut v = Vec::with_capacity(n.0);
        serde_json::to_writer(&mut v, self).map_err(|e| e.to_string())?;
        Ok(v)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expands_placeholders() {
        let (ids, st) = expand(&[0, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID], &[3, 4]).unwrap();
        assert_eq!(ids.len(), 3 + 3 + 4);
        assert_eq!(st, vec![2, 6]);
        assert!(ids[2..5].iter().all(|&t| t == IMAGE_TOKEN_ID) && ids[5] == 6);
        assert!(expand(&[IMAGE_TOKEN_ID], &[3, 3]).is_err());
    }

    /// A stand-in for tools/vision/vision_encoder.py: answers one request with `reply`, then the rows
    /// of its images (zeros) when `send_rows`; otherwise it sends nothing more and keeps the connection
    /// open. Returns its address and, when it is done, the request it was sent.
    pub(crate) async fn fake_encoder(reply: Value, send_rows: bool) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            let hdr = reply.to_string().into_bytes();
            s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
            s.write_all(&hdr).await.unwrap();
            if send_rows {
                let rows: u64 = reply["images"].as_array().map_or(0, |a| a.iter().map(|i| i["rows"].as_u64().unwrap()).sum());
                let n = rows as usize * IMAGE_DIM * 2;
                s.write_all(&(n as u64).to_le_bytes()).await.unwrap();
                let _ = s.write_all(&row_bytes(n)).await;
            } else {
                // the client must answer from the header alone: nothing else ever comes
                let _ = s.read(&mut [0u8; 1]).await;
            }
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// What the stand-in encoder sends as rows: a pattern, so that a test sees where each byte lands.
    fn row_bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[tokio::test]
    async fn rows_land_in_the_submit_part_without_a_copy() {
        let rows = [3u32, 5, 4];
        let (addr, _enc) = fake_encoder(reply_with_rows(&rows), true).await;
        let e = encode(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        let n = 12 * IMAGE_DIM * 2;
        assert_eq!(e.data.len(), 4 + 16 * 3 + n, "room for the span table, then the rows");
        let (at, hashes) = (e.data.as_ptr(), e.hashes.clone());
        let part = payload(&[7, 20, 40], e);
        assert_eq!(part.as_ptr(), at, "the same buffer: the rows are not copied");
        // the layout the engine reads (docs/protocol.md): u32 n, {u32 start, u32 rows, u64 hash} each, the rows
        let mut want = 3u32.to_le_bytes().to_vec();
        for (i, (start, r)) in [7u32, 20, 40].iter().zip(rows).enumerate() {
            want.extend_from_slice(&start.to_le_bytes());
            want.extend_from_slice(&r.to_le_bytes());
            want.extend_from_slice(&hashes[i].to_le_bytes());
        }
        want.extend_from_slice(&row_bytes(n));
        assert!(part == want, "span table and rows as before");
        // and the request the encoder gets is the same JSON as before, plus the cap
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let recs = vec![json!({"url": "data:image/png;base64,QUJD", "detail": "high"})];
        encode(&addr, &recs, T, 123).await.unwrap();
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": 123}));
        let bytes = EncodeRequest { images: &recs, max_rows: 123, cached_images: 0, cached_rows: 0, instance_id: None }.to_bytes().unwrap();
        assert_eq!(bytes, json!({"images": recs, "max_rows": 123}).to_string().into_bytes());
        assert_eq!(bytes.capacity(), bytes.len(), "sized once");
    }

    pub(crate) fn reply_with_rows(rows: &[u32]) -> Value {
        json!({"ok": true, "images": rows.iter().enumerate().map(|(i, r)| json!({"rows": r, "hash": i})).collect::<Vec<_>>()})
    }

    fn records(n: usize) -> Vec<Value> {
        vec![json!({"url": "data:image/png;base64,AAAA"}); n]
    }

    const T: Duration = Duration::from_secs(20);

    #[test]
    fn rows_in_flight() {
        assert_eq!(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, 80_000);
        // the estimate before the encoder answers: 1100 a picture, at most the request cap
        assert_eq!(rows_estimate(1, DEFAULT_MAX_IMAGE_ROWS), 1100);
        assert_eq!(rows_estimate(36, DEFAULT_MAX_IMAGE_ROWS), 39_600);
        assert_eq!(rows_estimate(37, DEFAULT_MAX_IMAGE_ROWS), 40_000);
        assert_eq!(rows_estimate(100, usize::MAX), MAX_TOTAL_IMAGE_ROWS);
        let b = RowsInFlight::new(10);
        let x = b.reserve(6).unwrap();
        assert_eq!(b.reserve(5).unwrap_err(), 6, "5 more do not fit: told what is in flight, and nothing is taken");
        let y = b.reserve(4).unwrap();
        assert_eq!((b.in_flight(), b.reserve(1).is_err()), (10, true));
        x.shrink_to(2);
        assert_eq!((x.rows(), b.in_flight()), (2, 6));
        x.shrink_to(9); // never grows
        assert_eq!((x.rows(), b.in_flight()), (2, 6));
        drop(y);
        assert_eq!(b.in_flight(), 2);
        drop(x);
        assert_eq!(b.in_flight(), 0);
        assert!(b.reserve(11).is_err() && b.reserve(10).is_ok());
        // from many threads at once the limit holds and everything comes back
        let b = RowsInFlight::new(1000);
        let over = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (b, over) = (b.clone(), over.clone());
                std::thread::spawn(move || {
                    for i in 0..20_000 {
                        if let Ok(h) = b.reserve(300 + i % 7) {
                            if b.in_flight() > 1000 {
                                over.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            h.shrink_to(100);
                        }
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert!(!over.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(b.in_flight(), 0);
    }

    #[tokio::test]
    async fn hundred_small_images_pass() {
        // 100 images of 383 rows (a 768 x 768 picture) are 38,300 rows: under the default cap
        let rows = vec![383u32; 100];
        assert!(rows.iter().sum::<u32>() as usize <= DEFAULT_MAX_IMAGE_ROWS);
        let (h, _) = spans(&reply_with_rows(&rows), 100, DEFAULT_MAX_IMAGE_ROWS, 0).unwrap();
        assert_eq!(h, rows);
        // and end to end with the stand-in encoder (short spans, so the test moves 3 MB rather than 392)
        let (addr, enc) = fake_encoder(reply_with_rows(&[3; 100]), true).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.rows.len(), e.data.len()), (100, 4 + 16 * 100 + 300 * IMAGE_DIM * 2));
        let sent = enc.await.unwrap();
        assert_eq!(sent["max_rows"], DEFAULT_MAX_IMAGE_ROWS, "the encoder is told the cap");
        assert_eq!(sent["images"].as_array().unwrap().len(), 100);
    }

    #[tokio::test]
    async fn rows_over_the_cap_are_refused_before_any_row_is_read() {
        // 41 full-size images (994 rows each) are 40,754 rows: over the default cap of 40,000
        let (addr, _enc) = fake_encoder(reply_with_rows(&[994; 41]), false).await;
        let t0 = Instant::now();
        let e = encode(&addr, &records(41), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 40000 image tokens per request (--max-image-rows); the images and video frames of this request take 40754");
        assert!(is_request_error(&e), "answered 400, not 503");
        assert!(t0.elapsed() < Duration::from_secs(5), "refused from the reply's header, without waiting for rows");
        // 40 of them are exactly 39,760: allowed
        assert!(spans(&reply_with_rows(&[994; 40]), 40, DEFAULT_MAX_IMAGE_ROWS, 0).is_ok());
    }

    #[tokio::test]
    async fn the_cap_is_a_setting() {
        // exactly at the cap passes, one row over does not
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 12, 0).is_ok());
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 11, 0).unwrap_err().starts_with("at most 11 image tokens"));
        // raised, 100 full-size images fit; the engine's frame limit is the ceiling whatever is asked
        assert!(spans(&reply_with_rows(&[994; 100]), 100, MAX_TOTAL_IMAGE_ROWS, 0).is_ok());
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        encode(&addr, &records(1), T, usize::MAX).await.unwrap();
        assert_eq!(enc.await.unwrap()["max_rows"], MAX_TOTAL_IMAGE_ROWS);
        assert!(MAX_TOTAL_IMAGE_ROWS * IMAGE_DIM * 2 + (8 << 20) <= crate::protocol::MAX_FRAME);
    }

    #[tokio::test]
    async fn errors_are_sorted_into_the_requests_and_the_encoders() {
        // an encoder that knows the cap stops early and says so: the request's fault
        let stop = json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 41 of 100 images already take 40754"});
        let (addr, _enc) = fake_encoder(stop, false).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
        // an unreadable image: the request's fault, as before
        let (addr, _enc) = fake_encoder(json!({"ok": false, "error": "cannot identify image file"}), false).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "cannot read the image: cannot identify image file");
        assert!(is_request_error(&e));
        // more than 100 images never reaches the encoder
        let e = encode("127.0.0.1:1", &records(101), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 100 images per request");
        // a broken or absent encoder is not the request's fault
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3, 3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(!is_request_error(&e), "{e}");
        let (addr, _enc) = fake_encoder(reply_with_rows(&[2000]), true).await;
        assert!(!is_request_error(&encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err()));
        let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().to_string();
        let e = encode(&gone, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("the image encoder is not reachable") && !is_request_error(&e), "{e}");
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let hex = |b: [u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        assert_eq!(hex(sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        // 56-byte two-block padding boundary + split across parts
        let v56 = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let want56 = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
        assert_eq!(hex(sha256(v56)), want56);
        assert_eq!(hex(sha256_parts(&[&v56[..2], &v56[2..31], &v56[31..]])), want56);
        // 112-byte multi-block vector split across unaligned parts
        let v112 = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        let want112 = "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1";
        assert_eq!(hex(sha256(v112)), want112);
        assert_eq!(hex(sha256_parts(&[&v112[..3], &v112[3..70], &v112[70..]])), want112);
    }

    fn reply_with_limits(rows: &[u32], max_rows: usize, max_images: usize) -> Value {
        reply_with_meta(rows, max_rows, max_images, "inst-1")
    }

    fn reply_with_meta(rows: &[u32], max_rows: usize, max_images: usize, instance_id: &str) -> Value {
        json!({
            "ok": true,
            "max_rows": max_rows,
            "max_images": max_images,
            "instance_id": instance_id,
            "images": rows.iter().enumerate().map(|(i, r)| json!({"rows": r, "hash": i})).collect::<Vec<_>>()
        })
    }

    /// Multi-request stand-in encoder that serves a sequence of `(reply, send_rows)` responses on one address.
    async fn fake_encoder_seq(replies: Vec<(Value, bool)>) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let mut seen = Vec::new();
            for (reply, send_rows) in replies {
                let (mut s, _) = l.accept().await.unwrap();
                let mut n4 = [0u8; 4];
                s.read_exact(&mut n4).await.unwrap();
                let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
                s.read_exact(&mut body).await.unwrap();
                seen.push(serde_json::from_slice(&body).unwrap());
                let hdr = reply.to_string().into_bytes();
                s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
                s.write_all(&hdr).await.unwrap();
                if send_rows {
                    let rows: u64 = reply["images"].as_array().map_or(0, |a| a.iter().map(|i| i["rows"].as_u64().unwrap()).sum());
                    let n = rows as usize * IMAGE_DIM * 2;
                    s.write_all(&(n as u64).to_le_bytes()).await.unwrap();
                    let _ = s.write_all(&row_bytes(n)).await;
                } else {
                    let _ = s.read(&mut [0u8; 1]).await;
                }
            }
            seen
        });
        (addr, h)
    }

    #[tokio::test]
    async fn encode_cached_hits_inline_and_fetches_only_misses() {
        let cache = ImageCache::new(64 << 20);
        let r1 = json!({"url": "data:image/png;base64,IMG_ONE"});
        let r2 = json!({"url": "data:image/png;base64,IMG_TWO"});
        let r3 = json!({"url": "data:image/png;base64,IMG_THREE"});

        // First call: 2 misses; encoder advertises its live limits
        let (addr1, enc1) = fake_encoder(reply_with_limits(&[3, 4], 40_000, 100), true).await;
        let (e1, h1, eh1) = encode_cached(&cache, &addr1, &[r1.clone(), r2.clone()], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((h1, eh1), (0, true));
        assert_eq!(e1.rows, vec![3, 4]);
        assert_eq!(enc1.await.unwrap()["images"].as_array().unwrap().len(), 2);

        // Second call: r1 & r2 cached, only r3 sent with cached_images=2, cached_rows=7
        let (addr2, enc2) = fake_encoder(reply_with_limits(&[5], 40_000, 100), true).await;
        let (e2, h2, eh2) = encode_cached(&cache, &addr2, &[r1.clone(), r2.clone(), r3.clone()], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((h2, eh2), (2, true));
        assert_eq!(e2.rows, vec![3, 4, 5]);
        let sent2 = enc2.await.unwrap();
        assert_eq!(sent2["images"], json!([r3]));
        assert_eq!(sent2["cached_images"], json!(2));
        assert_eq!(sent2["cached_rows"], json!(7));

        // Third call: all 3 cached -> sends lightweight images=[] limit check (cached_images=3, cached_rows=12)
        let (addr3, enc3) = fake_encoder(reply_with_limits(&[], 40_000, 100), true).await;
        let (e3, h3, eh3) = encode_cached(&cache, &addr3, &[r1, r2, r3], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((h3, eh3), (3, true));
        assert_eq!(e3.rows, vec![3, 4, 5]);
        assert_eq!(e3.data, e2.data);
        let sent3 = enc3.await.unwrap();
        assert_eq!(sent3["images"], json!([]));
        assert_eq!(sent3["cached_images"], json!(3));
        assert_eq!(sent3["cached_rows"], json!(12));
    }

    #[tokio::test]
    async fn legacy_encoder_without_limits_always_receives_full_request() {
        let cache = ImageCache::new(64 << 20);
        let r1 = json!({"url": "data:image/png;base64,LEG_ONE"});
        let r2 = json!({"url": "data:image/png;base64,LEG_TWO"});

        // Legacy encoder omits max_rows / max_images -> embedding_hashed is false (no KV reuse)
        let (addr1, enc1) = fake_encoder(reply_with_rows(&[3]), true).await;
        let (_, h1, eh1) = encode_cached(&cache, &addr1, &[r1.clone()], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((h1, eh1), (0, false));
        assert_eq!(enc1.await.unwrap()["images"].as_array().unwrap().len(), 1);

        // Even though r1 is cached, legacy encoder receives both r1 and r2 so its own caps apply
        let (addr2, enc2) = fake_encoder(reply_with_rows(&[3, 4]), true).await;
        let (e2, h2, eh2) = encode_cached(&cache, &addr2, &[r1, r2], T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((h2, eh2), (0, false));
        assert_eq!(e2.rows, vec![3, 4]);
        let sent2 = enc2.await.unwrap();
        assert_eq!(sent2["images"].as_array().unwrap().len(), 2);
        assert!(sent2.get("cached_images").is_none());
    }

    #[test]
    fn inline_cache_key_skips_ambiguous_multi_source_records() {
        let k_url = inline_cache_key(&json!({"url": "data:image/png;base64,AAA"})).unwrap();
        let k_data = inline_cache_key(&json!({"data": "AAA"})).unwrap();
        let k_src = inline_cache_key(&json!({"source": {"data": "AAA"}})).unwrap();
        assert_eq!(k_data, k_src, "bare base64 in data and source.data share a namespace");
        // Identical string in `url` vs `data` must not alias (data URLs vs bare base64)
        let k_data_url_str = inline_cache_key(&json!({"data": "data:image/png;base64,AAA"})).unwrap();
        assert_ne!(k_url, k_data_url_str);
        // Ambiguous records with multiple sources or remote URLs must not be cached in dsfront
        assert!(inline_cache_key(&json!({"url": "data:image/png;base64,AAA", "data": "BBB"})).is_none());
        assert!(inline_cache_key(&json!({"url": "https://example.com/a.png"})).is_none());
        assert!(inline_cache_key(&json!({"source": {"url": "https://example.com/a.png", "data": "AAA"}})).is_none());
    }

    #[tokio::test]
    async fn missing_image_hash_is_rejected() {
        let reply = json!({"ok": true, "images": [{"rows": 4}]});
        let (addr, _enc) = fake_encoder(reply, true).await;
        let err = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(err.contains("missing image hash"), "{err}");
    }

    #[tokio::test]
    async fn encoder_limits_apply_to_warm_cached_requests_and_refresh_on_restart() {
        let cache = ImageCache::new(64 << 20);
        let r1 = json!({"url": "data:image/png;base64,CAP_ONE"});
        let r2 = json!({"url": "data:image/png;base64,CAP_TWO"});
        let r3 = json!({"url": "data:image/png;base64,CAP_THREE"});

        // Encoder instance "inst-1" advertises max_rows=100, max_images=2
        let reply1 = json!({"ok": true, "max_rows": 100, "max_images": 2, "instance_id": "inst-1", "images": [{"rows": 60, "hash": 11}]});
        let (addr1, _enc1) = fake_encoder(reply1, true).await;
        let (_, h1, eh1) = encode_cached(&cache, &addr1, &[r1.clone()], T, 200).await.unwrap();
        assert_eq!((h1, eh1), (0, true));

        // Warm request with 3 images sends cached_images=1 + 2 misses -> live encoder rejects with max_images=2
        let reject_imgs = json!({"ok": false, "max_rows": 100, "max_images": 2, "instance_id": "inst-1", "error": "between 1 and 2 images per request"});
        let (addr_rej, enc_rej) = fake_encoder(reject_imgs, false).await;
        let err_imgs = encode_cached(&cache, &addr_rej, &[r1.clone(), r2.clone(), r3.clone()], T, 200).await.unwrap_err();
        assert!(err_imgs.contains("between 1 and 2 images per request"), "{err_imgs}");
        assert!(is_request_error(&err_imgs));
        let sent_rej = enc_rej.await.unwrap();
        assert_eq!(sent_rej["cached_images"], json!(1));
        assert_eq!(sent_rej["images"].as_array().unwrap().len(), 2);

        // Warm request with 60 cached + 60 miss passes cached_rows=60 so live encoder rejects before ViT
        let reject_rows = json!({"ok": false, "code": "too_many_rows", "max_rows": 100, "max_images": 2, "instance_id": "inst-1", "error": "at most 100 image tokens per request; the first 2 of 2 images already take 120"});
        let (addr2, enc2) = fake_encoder(reject_rows, false).await;
        let err_rows = encode_cached(&cache, &addr2, &[r1.clone(), r2.clone()], T, 200).await.unwrap_err();
        assert!(err_rows.starts_with("at most 100 image tokens per request"), "{err_rows}");
        assert!(is_request_error(&err_rows));
        let sent2 = enc2.await.unwrap();
        assert_eq!(sent2["cached_rows"], json!(60));
        assert_eq!(sent2["max_rows"], json!(200));

        // Encoder restarts as "inst-2" with lower --max-bytes: warm all-hit check sees new instance_id,
        // flushes dsfront's cache, and resends the full image so the new encoder rejects it.
        let (addr_restart, enc_restart) = fake_encoder_seq(vec![
            (reply_with_meta(&[], 100, 2, "inst-2"), true),
            (json!({"ok": false, "max_rows": 100, "max_images": 2, "instance_id": "inst-2", "error": "image larger than 1024 bytes"}), false),
        ])
        .await;
        let err_bytes = encode_cached(&cache, &addr_restart, &[r1.clone()], T, 200).await.unwrap_err();
        assert!(err_bytes.contains("image larger than 1024 bytes"), "{err_bytes}");
        assert!(is_request_error(&err_bytes));
        let seen = enc_restart.await.unwrap();
        assert_eq!(seen.len(), 2, "instance_id change must flush cache and resend full request");
        assert_eq!(seen[0]["images"], json!([]));
        assert_eq!(seen[0]["instance_id"], json!("inst-1"));
        assert_eq!(seen[1]["images"], json!([r1]));
        assert!(seen[1].get("instance_id").is_none());

        // Encoder restarts as "inst-3" with raised caps (max_rows=500, max_images=10): full request succeeds
        let (addr3, _enc3) = fake_encoder(reply_with_meta(&[60, 60, 60], 500, 10, "inst-3"), true).await;
        let (enc_ok, h3, eh3) = encode_cached(&cache, &addr3, &[r1.clone(), r2.clone(), r3.clone()], T, 200).await.unwrap();
        assert_eq!((h3, eh3), (0, true));
        assert_eq!(enc_ok.rows, vec![60, 60, 60]);

        // Subsequent warm request against "inst-3" serves all 3 from cache after 0-image live check
        let (addr4, enc4) = fake_encoder(reply_with_meta(&[], 500, 10, "inst-3"), true).await;
        let (enc_warm, h4, eh4) = encode_cached(&cache, &addr4, &[r1, r2, r3], T, 200).await.unwrap();
        assert_eq!((h4, eh4), (3, true));
        assert_eq!(enc_warm.rows, vec![60, 60, 60]);
        assert_eq!(enc4.await.unwrap()["images"], json!([]));
    }
}
