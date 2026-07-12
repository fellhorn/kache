use anyhow::{Context, Result};
use aws_smithy_http_client::{
    Builder as SmithyHttpClientBuilder,
    tls::{self, rustls_provider::CryptoMode},
};
use serde::{Deserialize, Serialize};
use std::time::Duration;

use crate::config::RemoteConfig;

// The ergonomic `get`/`head`/`put` helpers on an object store live on the
// `ObjectStoreExt` extension trait in object_store 0.14 (the core `ObjectStore`
// trait exposes only the `*_opts` variants + `list`).
#[cfg(any(feature = "gcp", feature = "azure"))]
use object_store::ObjectStoreExt;

/// Result of a download operation with timing breakdown.
pub struct DownloadResult {
    pub format: &'static str,
    /// Remote object key fetched for this download.
    pub object_key: String,
    pub compressed_bytes: u64,
    /// Uncompressed size in bytes.
    pub original_bytes: u64,
    /// Time spent on S3 GET + body collection only (excludes decompression/disk I/O).
    pub network_ms: u64,
    /// Time spent waiting for response headers across all GET requests (ms).
    pub request_ms: u64,
    /// Time spent reading response bodies across all GET requests (ms).
    pub body_ms: u64,
    /// Number of GET requests issued for this download.
    pub request_count: u32,
    /// Time spent in zstd decompression (ms).
    pub decompress_ms: u64,
    /// Time spent extracting the downloaded archive to the local store (ms).
    ///
    /// For streaming pack formats this includes zstd decode, tar unpacking,
    /// and filesystem writes.
    pub extract_ms: u64,
    /// Time spent on disk I/O (fs::write + permissions + atomic rename), ms.
    pub disk_io_ms: u64,
    /// Number of v2 blobs that were already local (skipped download).
    pub blobs_skipped: u32,
    /// Total number of v2 blobs for this entry.
    pub blobs_total: u32,
}

/// Result of an upload operation with timing breakdown.
pub struct UploadResult {
    /// Total compressed bytes uploaded.
    pub compressed_bytes: u64,
    /// Time spent in zstd compression (ms).
    pub compression_ms: u64,
    /// Total time for HEAD requests (existence checks), ms.
    pub head_checks_ms: u64,
    /// Actual PUT time only (ms).
    pub network_ms: u64,
}

pub async fn create_s3_client(
    remote: &RemoteConfig,
    pool_idle_secs: u64,
) -> Result<aws_sdk_s3::Client> {
    // Build one ring-backed HTTPS client and share it across both the
    // aws-config credential-resolution path and the S3 client. Injecting it
    // is what lets us drop `default-https-client` (which would otherwise
    // force the aws-lc-rs crypto provider, pulling `aws-lc-sys`). See the TLS
    // note in Cargo.toml.
    let http_client = SmithyHttpClientBuilder::new()
        .tls_provider(tls::Provider::Rustls(CryptoMode::Ring))
        .pool_idle_timeout(Duration::from_secs(pool_idle_secs))
        .build_https();

    let mut config_builder = aws_config::defaults(aws_config::BehaviorVersion::latest())
        .http_client(http_client.clone())
        .region(aws_config::Region::new(remote.region.clone()));

    if let Some(profile) = &remote.profile {
        config_builder = config_builder.profile_name(profile);
    }

    let has_access = std::env::var("KACHE_S3_ACCESS_KEY").ok();
    let has_secret = std::env::var("KACHE_S3_SECRET_KEY").ok();
    match (&has_access, &has_secret) {
        (Some(access_key), Some(secret_key)) => {
            config_builder =
                config_builder.credentials_provider(aws_sdk_s3::config::Credentials::new(
                    access_key,
                    secret_key,
                    None,
                    None,
                    "kache-env",
                ));
        }
        (Some(_), None) => {
            tracing::warn!(
                "KACHE_S3_ACCESS_KEY is set but KACHE_S3_SECRET_KEY is missing — ignoring partial credentials"
            );
        }
        (None, Some(_)) => {
            tracing::warn!(
                "KACHE_S3_SECRET_KEY is set but KACHE_S3_ACCESS_KEY is missing — ignoring partial credentials"
            );
        }
        (None, None) => {}
    }

    let sdk_config = config_builder.load().await;
    let mut s3_config = aws_sdk_s3::config::Builder::from(&sdk_config).force_path_style(true);

    s3_config = s3_config.http_client(http_client);
    tracing::debug!(pool_idle_secs, "S3 HTTP client configured");

    if let Some(endpoint) = &remote.endpoint {
        s3_config = s3_config.endpoint_url(endpoint);
    }

    Ok(aws_sdk_s3::Client::from_conf(s3_config.build()))
}

/// Buffered object body plus the request/body timing split the download
/// telemetry ([`DownloadResult`]) reports. `request_ms` covers the round-trip
/// to first response (headers); `body_ms` covers draining the body.
pub struct GetBody {
    pub bytes: bytes::Bytes,
    pub request_ms: u64,
    pub body_ms: u64,
}

/// A configured remote object-store client.
///
/// `S3` is the always-on `aws-sdk-s3` path (AWS + every S3-compatible store:
/// MinIO, Ceph, R2, …). `Cloud` wraps an `object_store` backend for GCS/Azure
/// and only exists when the `gcp`/`azure` feature is compiled. All higher-level
/// remote logic ([`crate::remote_layout::RemoteLayout`] + the manifest/shard
/// helpers below) is expressed against these backend-agnostic primitives, so
/// the pack/extract/integrity code is shared verbatim across backends.
///
/// `bucket` is threaded through every method for the S3 arm; the `Cloud` arm
/// ignores it because `object_store` bakes the bucket/container into the store
/// at construction time.
#[derive(Clone, Debug)]
pub enum RemoteClient {
    S3(aws_sdk_s3::Client),
    #[cfg(any(feature = "gcp", feature = "azure"))]
    Cloud(std::sync::Arc<dyn object_store::ObjectStore>),
}

impl RemoteClient {
    /// HEAD-equivalent existence check for `key`. A missing object is `Ok(false)`,
    /// not an error (mirrors the S3 `head_object` 404 handling).
    pub async fn exists(&self, bucket: &str, key: &str) -> Result<bool> {
        match self {
            RemoteClient::S3(client) => {
                match client.head_object().bucket(bucket).key(key).send().await {
                    Ok(_) => Ok(true),
                    Err(e) => {
                        let http_status = e.raw_response().map(|r| r.status().as_u16());
                        let err = e.into_service_error();
                        if crate::remote_layout::is_missing_head_object(&err) {
                            Ok(false)
                        } else {
                            Err(anyhow::anyhow!(
                                "S3 head_object error for s3://{bucket}/{key}: {}",
                                crate::remote_layout::describe_head_object_error(&err, http_status)
                            ))
                        }
                    }
                }
            }
            #[cfg(any(feature = "gcp", feature = "azure"))]
            RemoteClient::Cloud(store) => {
                match store.head(&object_store::path::Path::from(key)).await {
                    Ok(_) => Ok(true),
                    Err(object_store::Error::NotFound { .. }) => Ok(false),
                    Err(e) => {
                        Err(anyhow::Error::new(e)
                            .context(format!("head object {key} in cloud store")))
                    }
                }
            }
        }
    }

    /// GET an object that is expected to exist (the large entry pack). A 404 is
    /// mapped to an [`crate::remote_layout::EntryNotFound`] error so callers can
    /// downcast and take the clean-miss path instead of treating it as a
    /// transfer failure (#485 Phase 0).
    pub async fn get_required(&self, bucket: &str, key: &str) -> Result<GetBody> {
        match self {
            RemoteClient::S3(client) => {
                let request_start = std::time::Instant::now();
                let resp = client
                    .get_object()
                    .bucket(bucket)
                    .key(key)
                    .send()
                    .await
                    .map_err(|e| {
                        if crate::remote_layout::is_missing_get_object(&e) {
                            anyhow::Error::new(crate::remote_layout::EntryNotFound)
                                .context(format!("object not found (GET 404): s3://{bucket}/{key}"))
                        } else {
                            anyhow::Error::new(e).context("downloading object from S3")
                        }
                    })?;
                let request_ms = request_start.elapsed().as_millis() as u64;

                let body_start = std::time::Instant::now();
                let body = resp
                    .body
                    .collect()
                    .await
                    .context("reading object response body")?;
                let body_ms = body_start.elapsed().as_millis() as u64;

                Ok(GetBody {
                    bytes: body.into_bytes(),
                    request_ms,
                    body_ms,
                })
            }
            #[cfg(any(feature = "gcp", feature = "azure"))]
            RemoteClient::Cloud(store) => {
                let request_start = std::time::Instant::now();
                let result = store
                    .get(&object_store::path::Path::from(key))
                    .await
                    .map_err(|e| match e {
                        object_store::Error::NotFound { .. } => {
                            anyhow::Error::new(crate::remote_layout::EntryNotFound)
                                .context(format!("object not found (404): {key}"))
                        }
                        other => {
                            anyhow::Error::new(other).context("downloading object from cloud store")
                        }
                    })?;
                let request_ms = request_start.elapsed().as_millis() as u64;

                let body_start = std::time::Instant::now();
                let bytes = result
                    .bytes()
                    .await
                    .context("reading object body from cloud store")?;
                let body_ms = body_start.elapsed().as_millis() as u64;

                Ok(GetBody {
                    bytes,
                    request_ms,
                    body_ms,
                })
            }
        }
    }

    /// GET a small metadata object (manifest / shard). Returns `Ok(None)` on a
    /// 404. Enforces the [`MAX_METADATA_BYTES`] cap *before* draining the body,
    /// so a hostile remote can't force a huge allocation on the fan-out-heavy
    /// prefetch/plan path.
    pub async fn get_metadata(&self, bucket: &str, key: &str) -> Result<Option<bytes::Bytes>> {
        match self {
            RemoteClient::S3(client) => {
                match client.get_object().bucket(bucket).key(key).send().await {
                    Ok(resp) => {
                        reject_oversized_metadata("metadata", resp.content_length())?;
                        let body = resp
                            .body
                            .collect()
                            .await
                            .context("reading metadata response body")?;
                        Ok(Some(body.into_bytes()))
                    }
                    Err(e) => {
                        if crate::remote_layout::is_missing_get_object(&e) {
                            Ok(None)
                        } else {
                            Err(anyhow::Error::new(e).context("downloading metadata from S3"))
                        }
                    }
                }
            }
            #[cfg(any(feature = "gcp", feature = "azure"))]
            RemoteClient::Cloud(store) => {
                match store.get(&object_store::path::Path::from(key)).await {
                    Ok(result) => {
                        reject_oversized_metadata("metadata", Some(result.meta.size as i64))?;
                        let bytes = result
                            .bytes()
                            .await
                            .context("reading metadata body from cloud store")?;
                        Ok(Some(bytes))
                    }
                    Err(object_store::Error::NotFound { .. }) => Ok(None),
                    Err(e) => {
                        Err(anyhow::Error::new(e).context("downloading metadata from cloud store"))
                    }
                }
            }
        }
    }

    /// PUT an object. `content_type` is set on the S3 arm (cosmetic metadata for
    /// JSON objects); the cloud arm stores the bytes without a content type,
    /// which is irrelevant here because kache addresses objects by key.
    pub async fn put(
        &self,
        bucket: &str,
        key: &str,
        body: Vec<u8>,
        content_type: Option<&str>,
    ) -> Result<()> {
        match self {
            RemoteClient::S3(client) => {
                let mut req = client
                    .put_object()
                    .bucket(bucket)
                    .key(key)
                    .body(body.into());
                if let Some(ct) = content_type {
                    req = req.content_type(ct);
                }
                req.send().await.context("uploading object to S3")?;
                Ok(())
            }
            #[cfg(any(feature = "gcp", feature = "azure"))]
            RemoteClient::Cloud(store) => {
                let _ = content_type;
                store
                    .put(
                        &object_store::path::Path::from(key),
                        object_store::PutPayload::from(body),
                    )
                    .await
                    .context("uploading object to cloud store")?;
                Ok(())
            }
        }
    }

    /// List every full object key under `prefix`.
    pub async fn list_prefix(&self, bucket: &str, prefix: &str) -> Result<Vec<String>> {
        match self {
            RemoteClient::S3(client) => {
                let mut keys = Vec::new();
                let mut continuation_token: Option<String> = None;
                loop {
                    let mut req = client.list_objects_v2().bucket(bucket).prefix(prefix);
                    if let Some(token) = &continuation_token {
                        req = req.continuation_token(token);
                    }
                    let resp = req.send().await.context("listing objects from S3")?;
                    for obj in resp.contents() {
                        if let Some(key) = obj.key() {
                            keys.push(key.to_string());
                        }
                    }
                    // A truncated response must carry a continuation token. Some
                    // non-AWS S3 implementations (MinIO/Ceph RGW/R2/proxies) have
                    // emitted is_truncated=true with a missing/empty token; treat
                    // that as end-of-pagination rather than re-listing page 1
                    // forever.
                    match resp.next_continuation_token() {
                        Some(token) if resp.is_truncated == Some(true) && !token.is_empty() => {
                            continuation_token = Some(token.to_string());
                        }
                        _ => break,
                    }
                }
                Ok(keys)
            }
            #[cfg(any(feature = "gcp", feature = "azure"))]
            RemoteClient::Cloud(store) => {
                use futures::StreamExt;
                // object_store's list auto-paginates internally, so no manual
                // continuation-token loop (and no empty-token guard) is needed.
                let mut stream = store.list(Some(&object_store::path::Path::from(prefix)));
                let mut keys = Vec::new();
                while let Some(meta) = stream.next().await {
                    let meta = meta.context("listing objects from cloud store")?;
                    keys.push(meta.location.as_ref().to_string());
                }
                Ok(keys)
            }
        }
    }
}

/// Build the remote client for the configured backend. S3 uses the tuned
/// `aws-sdk-s3` path; GCS/Azure use `object_store` and require the matching
/// Cargo feature — selecting one without it is a clean runtime error.
pub async fn create_backend(remote: &RemoteConfig, pool_idle_secs: u64) -> Result<RemoteClient> {
    match remote.backend {
        crate::config::RemoteBackendKind::S3 => Ok(RemoteClient::S3(
            create_s3_client(remote, pool_idle_secs).await?,
        )),
        #[cfg(feature = "gcp")]
        crate::config::RemoteBackendKind::Gcs => create_gcs_backend(remote),
        #[cfg(not(feature = "gcp"))]
        crate::config::RemoteBackendKind::Gcs => anyhow::bail!(
            "remote type \"gcs\" requires a kache build with the `gcp` feature \
             (build/install kache with --features gcp)"
        ),
        #[cfg(feature = "azure")]
        crate::config::RemoteBackendKind::Azure => create_azure_backend(remote),
        #[cfg(not(feature = "azure"))]
        crate::config::RemoteBackendKind::Azure => anyhow::bail!(
            "remote type \"azure\" requires a kache build with the `azure` feature \
             (build/install kache with --features azure)"
        ),
    }
}

/// GCS backend via `object_store`. Auth uses native GCP resolution:
/// `from_env()` honors `GOOGLE_APPLICATION_CREDENTIALS` / `SERVICE_ACCOUNT` and
/// falls back to the GCE/GKE metadata server (workload identity) when no static
/// credentials are present. `KACHE_GCS_SA_KEY_PATH` / `KACHE_GCS_SA_KEY` are
/// thin overrides for an explicit service-account JSON key.
#[cfg(feature = "gcp")]
fn create_gcs_backend(remote: &RemoteConfig) -> Result<RemoteClient> {
    // object_store builds its reqwest client from `rustls-no-provider`, so the
    // process-wide ring CryptoProvider must be installed first (same reason the
    // planner client installs it). Idempotent.
    crate::planner_client::ensure_crypto_provider();

    let mut builder =
        object_store::gcp::GoogleCloudStorageBuilder::from_env().with_bucket_name(&remote.bucket);
    if let Ok(path) = std::env::var("KACHE_GCS_SA_KEY_PATH") {
        builder = builder.with_service_account_path(path);
    } else if let Ok(key) = std::env::var("KACHE_GCS_SA_KEY") {
        builder = builder.with_service_account_key(key);
    }
    let store = builder.build().context("building GCS backend")?;
    Ok(RemoteClient::Cloud(std::sync::Arc::new(store)))
}

/// Azure Blob backend via `object_store`. `bucket` maps to the container name.
/// `from_env()` reads `AZURE_STORAGE_*`; managed/workload identity is used
/// automatically when no static credentials are set. `KACHE_AZURE_ACCOUNT` and
/// `KACHE_AZURE_USE_CLI` are thin overrides.
#[cfg(feature = "azure")]
fn create_azure_backend(remote: &RemoteConfig) -> Result<RemoteClient> {
    crate::planner_client::ensure_crypto_provider();

    let mut builder =
        object_store::azure::MicrosoftAzureBuilder::from_env().with_container_name(&remote.bucket);
    if let Ok(account) = std::env::var("KACHE_AZURE_ACCOUNT") {
        builder = builder.with_account(account);
    }
    if std::env::var("KACHE_AZURE_USE_CLI").is_ok() {
        builder = builder.with_use_azure_cli(true);
    }
    let store = builder.build().context("building Azure backend")?;
    Ok(RemoteClient::Cloud(std::sync::Arc::new(store)))
}

const MANIFEST_PREFIX: &str = "_manifests";
pub const MANIFEST_VERSION: &str = "v3";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub cache_key: String,
    pub crate_name: String,
    pub compile_time_ms: u64,
    pub artifact_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildManifest {
    /// 3 = current build-manifest schema used alongside the v3 remote entry layout.
    #[serde(default)]
    pub version: u32,
    pub created: String,
    pub manifest_key: String,
    pub entries: Vec<ManifestEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShardEntry {
    pub cache_key: String,
    pub crate_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Shard {
    pub version: u32,
    pub entries: Vec<ShardEntry>,
}

/// Manifests and shards are small JSON documents (a few MB at most). Reject
/// anything larger up front so a compromised or hostile remote can't exhaust
/// memory by serving a giant object on the prefetch/plan path, where many of
/// these are fetched concurrently. Guards the honest-`Content-Length` case;
/// a remote that lies about its length is already an integrity problem.
const MAX_METADATA_BYTES: i64 = 64 * 1024 * 1024; // 64 MiB

fn reject_oversized_metadata(kind: &str, content_length: Option<i64>) -> Result<()> {
    if let Some(len) = content_length
        && len > MAX_METADATA_BYTES
    {
        anyhow::bail!("{kind} object too large: {len} bytes (max {MAX_METADATA_BYTES})");
    }
    Ok(())
}

pub async fn download_manifest(
    client: &RemoteClient,
    bucket: &str,
    prefix: &str,
    manifest_key: &str,
) -> Result<BuildManifest> {
    let object_key = format!("{prefix}/{MANIFEST_PREFIX}/{manifest_key}.json");

    // A missing manifest is an error here, not a clean miss: callers log it and
    // skip manifest-driven prefetch (see daemon::monolithic_manifest_prefetch).
    let bytes = client
        .get_metadata(bucket, &object_key)
        .await
        .context("downloading manifest")?
        .with_context(|| format!("manifest not found: {object_key}"))?;

    serde_json::from_slice(&bytes).context("parsing manifest JSON")
}

pub async fn upload_manifest(
    client: &RemoteClient,
    bucket: &str,
    prefix: &str,
    manifest_key: &str,
    manifest: &BuildManifest,
) -> Result<()> {
    let object_key = format!("{prefix}/{MANIFEST_PREFIX}/{manifest_key}.json");
    let body = serde_json::to_vec_pretty(manifest).context("serializing manifest")?;

    client
        .put(bucket, &object_key, body, Some("application/json"))
        .await
        .context("uploading manifest")
}

/// Format: `{prefix}/_manifests/v3/{namespace}/shards/{shard_hash}.json`
pub fn shard_object_key(prefix: &str, namespace: &str, shard_hash: &str) -> String {
    format!("{prefix}/{MANIFEST_PREFIX}/{MANIFEST_VERSION}/{namespace}/shards/{shard_hash}.json")
}

pub async fn download_shard(
    client: &RemoteClient,
    bucket: &str,
    prefix: &str,
    namespace: &str,
    shard_hash: &str,
) -> Result<Option<Shard>> {
    let object_key = shard_object_key(prefix, namespace, shard_hash);

    // A missing shard is a clean absence (Ok(None)), not an error.
    match client
        .get_metadata(bucket, &object_key)
        .await
        .context("downloading shard")?
    {
        Some(bytes) => {
            let shard: Shard = serde_json::from_slice(&bytes).context("parsing shard JSON")?;
            Ok(Some(shard))
        }
        None => Ok(None),
    }
}

pub async fn upload_shard(
    client: &RemoteClient,
    bucket: &str,
    prefix: &str,
    namespace: &str,
    shard_hash: &str,
    shard: &Shard,
) -> Result<()> {
    let object_key = shard_object_key(prefix, namespace, shard_hash);
    let body = serde_json::to_vec_pretty(shard).context("serializing shard")?;

    client
        .put(bucket, &object_key, body, Some("application/json"))
        .await
        .context("uploading shard")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_s3_client_builds_with_profile_and_endpoint() {
        // Config-only (no network): a RemoteConfig with both a named profile and
        // a custom endpoint exercises the profile_name and endpoint_url branches
        // of create_s3_client. Building the client must succeed offline.
        let remote = RemoteConfig {
            backend: crate::config::RemoteBackendKind::S3,
            bucket: "b".to_string(),
            endpoint: Some("http://localhost:9000".to_string()),
            region: "us-east-1".to_string(),
            prefix: "artifacts".to_string(),
            profile: Some("my-profile".to_string()),
        };
        let _client = create_s3_client(&remote, 30)
            .await
            .expect("client builds offline with profile + endpoint");
    }

    #[tokio::test]
    async fn create_s3_client_builds_without_profile_or_endpoint() {
        // The plain path (no profile, no custom endpoint) also builds.
        let remote = RemoteConfig {
            backend: crate::config::RemoteBackendKind::S3,
            bucket: "b".to_string(),
            endpoint: None,
            region: "us-east-1".to_string(),
            prefix: "artifacts".to_string(),
            profile: None,
        };
        let _client = create_s3_client(&remote, 30)
            .await
            .expect("client builds offline with defaults");
    }

    /// Selecting a cloud backend in a build without the matching feature must
    /// fail with a clear, actionable message rather than panicking. Gated to
    /// the default build (no `gcp` feature) since with the feature enabled
    /// `create_backend` would instead attempt a real GCS client construction.
    #[cfg(not(feature = "gcp"))]
    #[tokio::test]
    async fn create_backend_gcs_without_feature_errors_clearly() {
        let remote = RemoteConfig {
            backend: crate::config::RemoteBackendKind::Gcs,
            bucket: "b".to_string(),
            endpoint: None,
            region: "us-east-1".to_string(),
            prefix: "artifacts".to_string(),
            profile: None,
        };
        let err = create_backend(&remote, 30)
            .await
            .expect_err("gcs backend without the gcp feature must error");
        assert!(
            err.to_string().contains("--features gcp"),
            "unexpected message: {err}"
        );
    }

    #[test]
    fn test_manifest_serde_roundtrip() {
        let manifest = BuildManifest {
            version: 3,
            created: "2025-01-01T00:00:00Z".to_string(),
            manifest_key: "x86_64-unknown-linux-gnu".to_string(),
            entries: vec![
                ManifestEntry {
                    cache_key: "abc123".to_string(),
                    crate_name: "serde".to_string(),
                    compile_time_ms: 5000,
                    artifact_size: 1024 * 1024,
                },
                ManifestEntry {
                    cache_key: "def456".to_string(),
                    crate_name: "tokio".to_string(),
                    compile_time_ms: 200,
                    artifact_size: 512,
                },
            ],
        };
        let json = serde_json::to_string(&manifest).unwrap();
        let parsed: BuildManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(parsed.entries[0].crate_name, "serde");
        assert_eq!(parsed.entries[0].compile_time_ms, 5000);
        assert_eq!(parsed.manifest_key, "x86_64-unknown-linux-gnu");
    }

    #[test]
    fn test_manifest_legacy_no_version_field() {
        let json = r#"{"created":"2025-01-01T00:00:00Z","manifest_key":"test","entries":[]}"#;
        let parsed: BuildManifest = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.version, 0);
    }

    #[test]
    fn test_manifest_empty_entries() {
        let manifest = BuildManifest {
            version: 3,
            created: "2025-01-01T00:00:00Z".to_string(),
            manifest_key: "test".to_string(),
            entries: vec![],
        };
        let json = serde_json::to_string(&manifest).unwrap();
        let parsed: BuildManifest = serde_json::from_str(&json).unwrap();
        assert!(parsed.entries.is_empty());
    }

    #[test]
    fn test_shard_serde_roundtrip() {
        let shard = Shard {
            version: 3,
            entries: vec![
                ShardEntry {
                    cache_key: "abc123".to_string(),
                    crate_name: "serde".to_string(),
                },
                ShardEntry {
                    cache_key: "def456".to_string(),
                    crate_name: "syn".to_string(),
                },
            ],
        };
        let json = serde_json::to_string(&shard).unwrap();
        let parsed: Shard = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.entries.len(), 2);
        assert_eq!(parsed.entries[0].crate_name, "serde");
    }

    #[test]
    fn test_shard_object_key() {
        let key = shard_object_key("artifacts", "x86_64-linux/abc123/release", "deadbeef");
        assert_eq!(
            key,
            "artifacts/_manifests/v3/x86_64-linux/abc123/release/shards/deadbeef.json"
        );
    }

    #[test]
    fn reject_oversized_metadata_allows_small_and_absent_lengths() {
        // No advertised length -> can't pre-check, allow.
        assert!(reject_oversized_metadata("manifest", None).is_ok());
        // Small object, well under the 64 MiB cap.
        assert!(reject_oversized_metadata("manifest", Some(1024)).is_ok());
        // Exactly at the cap is still allowed (the guard is strictly greater).
        assert!(reject_oversized_metadata("shard", Some(MAX_METADATA_BYTES)).is_ok());
    }

    #[test]
    fn reject_oversized_metadata_rejects_over_cap() {
        let err = reject_oversized_metadata("manifest", Some(MAX_METADATA_BYTES + 1))
            .expect_err("over-cap length must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("too large"), "unexpected message: {msg}");
        assert!(
            msg.contains("manifest"),
            "should name the object kind: {msg}"
        );
    }

    // ── Mock-S3 round-trips ─────────────────────────────────────────────────
    //
    // These drive the real aws-sdk-s3 client against an in-process wire mock
    // (no network), exercising our request construction + response parsing for
    // the manifest/shard object paths.
    use aws_smithy_http_client::test_util::wire::{ReplayedEvent, WireMockServer};

    /// Build an S3-backed [`RemoteClient`] whose HTTP traffic is served by
    /// `server`, replaying the canned `events` in request order.
    async fn mock_client(events: Vec<ReplayedEvent>) -> (WireMockServer, RemoteClient) {
        let server = WireMockServer::start(events).await;
        let conf = aws_sdk_s3::config::Builder::new()
            .behavior_version(aws_sdk_s3::config::BehaviorVersion::latest())
            .region(aws_sdk_s3::config::Region::new("us-east-1"))
            .credentials_provider(aws_sdk_s3::config::Credentials::new(
                "AK", "SK", None, None, "test",
            ))
            .endpoint_url(server.endpoint_url())
            .http_client(server.http_client())
            .force_path_style(true)
            .build();
        (
            server,
            RemoteClient::S3(aws_sdk_s3::Client::from_conf(conf)),
        )
    }

    fn sample_manifest() -> BuildManifest {
        BuildManifest {
            version: 3,
            created: "2025-01-01T00:00:00Z".to_string(),
            manifest_key: "x86_64-unknown-linux-gnu".to_string(),
            entries: vec![ManifestEntry {
                cache_key: "abc".to_string(),
                crate_name: "serde".to_string(),
                compile_time_ms: 10,
                artifact_size: 100,
            }],
        }
    }

    #[tokio::test]
    async fn download_manifest_parses_a_served_json_object() {
        let body = serde_json::to_vec(&sample_manifest()).unwrap();
        let (server, client) = mock_client(vec![ReplayedEvent::with_body(&body)]).await;

        let got = download_manifest(&client, "bucket", "prefix", "key")
            .await
            .expect("download should succeed");
        assert_eq!(got.entries.len(), 1);
        assert_eq!(got.entries[0].crate_name, "serde");
        server.shutdown();
    }

    #[tokio::test]
    async fn upload_manifest_puts_without_error() {
        // Exercises PutObject request construction + signing against the mock;
        // a 200 OK is all the operation needs. (The wire mock records only
        // connection/response events, not the request URI, so we assert on the
        // operation result rather than the path.)
        let (server, client) = mock_client(vec![ReplayedEvent::ok()]).await;
        upload_manifest(&client, "bucket", "prefix", "mykey", &sample_manifest())
            .await
            .expect("upload should succeed");
        assert_eq!(server.events().len(), 3, "one request round-trip expected");
        server.shutdown();
    }

    #[tokio::test]
    async fn download_shard_found_parses_json() {
        let shard = Shard {
            version: 3,
            entries: vec![ShardEntry {
                cache_key: "k1".to_string(),
                crate_name: "tokio".to_string(),
            }],
        };
        let body = serde_json::to_vec(&shard).unwrap();
        let (server, client) = mock_client(vec![ReplayedEvent::with_body(&body)]).await;

        let got = download_shard(&client, "bucket", "prefix", "ns", "hash")
            .await
            .expect("download should succeed")
            .expect("shard should be present");
        assert_eq!(got.entries, shard.entries);
        server.shutdown();
    }

    #[tokio::test]
    async fn download_shard_missing_returns_none() {
        // A 404 with the S3 NoSuchKey error code maps to Ok(None), not an error.
        let not_found = ReplayedEvent::HttpResponse {
            status: 404,
            body: bytes::Bytes::from_static(
                b"<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code>\
                  <Message>The specified key does not exist.</Message></Error>",
            ),
        };
        let (server, client) = mock_client(vec![not_found]).await;
        let got = download_shard(&client, "bucket", "prefix", "ns", "missing")
            .await
            .expect("a 404 NoSuchKey must not be an error");
        assert!(got.is_none());
        server.shutdown();
    }
}
