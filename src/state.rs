use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use tokio::sync::{Mutex, Semaphore};

use crate::config::{Config, ServerEntry};

pub struct GpuSet {
    pub name: String,
    pub servers: Vec<ServerEntry>,
    pub models_path: String,
    pub semaphore: Arc<Semaphore>,
    pub next_server: AtomicUsize,
    /// Dynamically registered nodes are commonly addressed by IP and use a
    /// locally issued/self-signed certificate.
    pub trust_invalid_tls: bool,
    /// Prefix applied to model ids exposed by dynamically registered hosts.
    /// The backend still receives its original, unprefixed id.
    pub model_prefix: Option<String>,
}

pub struct ModelEntry {
    pub gpu_sets: Vec<Arc<GpuSet>>,
    /// The `data[]` object exactly as the backend reported it, so backend-specific
    /// fields (llama.cpp's `meta`, vLLM/sglang's `max_model_len`, `root`, ...)
    /// survive the trip through the proxy.
    pub info: serde_json::Value,
    /// The matching entry from llama.cpp's second top-level block, `models[]`
    /// (the Ollama-style listing). `None` for backends that don't emit one.
    pub listing: Option<serde_json::Value>,
    /// Model id understood by the selected backend.
    pub backend_id: String,
}

pub struct AppState {
    pub api_tokens: HashSet<String>,
    pub gpu_sets: ArcSwap<Vec<Arc<GpuSet>>>,
    pub model_map: ArcSwap<HashMap<String, ModelEntry>>,
    pub http_client: reqwest::Client,
    pub registered_host_client: reqwest::Client,
    pub discovered_hosts_path: PathBuf,
    registration_lock: Mutex<()>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct DiscoveredHost {
    pub host: IpAddr,
    pub port: u16,
    pub api_key: String,
}

impl AppState {
    pub fn from_config(config: Config, discovered_hosts_path: PathBuf) -> Self {
        let gpu_sets: Vec<Arc<GpuSet>> = config
            .servers
            .into_iter()
            .map(|(name, servers)| {
                Arc::new(GpuSet {
                    name,
                    servers,
                    models_path: "/v1/models".into(),
                    semaphore: Arc::new(Semaphore::new(1)),
                    next_server: AtomicUsize::new(0),
                    trust_invalid_tls: false,
                    model_prefix: None,
                })
            })
            .collect();

        Self {
            api_tokens: config.api_tokens.into_iter().collect(),
            gpu_sets: ArcSwap::new(Arc::new(gpu_sets)),
            model_map: ArcSwap::new(Arc::new(HashMap::new())),
            http_client: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(5))
                .build()
                .unwrap(),
            registered_host_client: reqwest::Client::builder()
                .connect_timeout(std::time::Duration::from_secs(5))
                .danger_accept_invalid_certs(true)
                .build()
                .unwrap(),
            discovered_hosts_path,
            registration_lock: Mutex::new(()),
        }
    }

    pub async fn discover_models(&self) {
        let mut new_map: HashMap<String, ModelEntry> = HashMap::new();

        let gpu_sets = self.gpu_sets.load_full();
        for gpu_set in gpu_sets.iter() {
            let url = format!(
                "{}{}",
                gpu_set.servers[0].url().trim_end_matches('/'),
                gpu_set.models_path,
            );

            let mut req = self.client_for(gpu_set).get(&url);
            if let Some(token) = gpu_set.servers[0].token() {
                req = req.bearer_auth(token);
            }

            let resp = match req.send().await {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(gpu_set = %gpu_set.name, "failed to query models: {e}");
                    continue;
                }
            };

            let body: serde_json::Value = match resp.json().await {
                Ok(b) => b,
                Err(e) => {
                    tracing::warn!(gpu_set = %gpu_set.name, "failed to parse models response: {e}");
                    continue;
                }
            };

            let listings = body.get("models").and_then(|m| m.as_array());

            let data = body
                .get("data")
                .and_then(|d| d.as_array())
                .map(Vec::as_slice);
            let synthesized;
            let data = if data.is_some() {
                data
            } else {
                synthesized = listings.map(|items| {
                    items
                        .iter()
                        .filter_map(|item| {
                            let id = item
                                .get("id")
                                .or_else(|| item.get("model"))
                                .and_then(|value| value.as_str())?;
                            Some(serde_json::json!({ "id": id, "object": "model" }))
                        })
                        .collect::<Vec<_>>()
                });
                synthesized.as_deref()
            };

            if let Some(data) = data {
                // Strata's model objects have no `owned_by`; its `/props` says who it is.
                let fallback = if data.iter().any(|model| engine_name(model).is_none()) {
                    self.engine_from_props(gpu_set).await
                } else {
                    None
                };
                for model in data {
                    if let Some(id) = model.get("id").and_then(|i| i.as_str()) {
                        let exposed_id = gpu_set
                            .model_prefix
                            .as_ref()
                            .map(|prefix| format!("{prefix}/{id}"))
                            .unwrap_or_else(|| id.to_string());
                        let mut info = model.clone();
                        info["id"] = serde_json::Value::String(exposed_id.clone());
                        fill_context_fields(&mut info);
                        if info.get("engine").is_none()
                            && let Some(engine) = engine_name(model).or_else(|| fallback.clone())
                        {
                            info["engine"] = engine.into();
                        }
                        if let Some(prefix) = gpu_set.model_prefix.as_deref()
                            && let Some(aliases) =
                                info.get_mut("aliases").and_then(|v| v.as_array_mut())
                        {
                            for alias in aliases {
                                if let Some(value) = alias.as_str() {
                                    *alias = serde_json::Value::String(format!("{prefix}/{value}"));
                                }
                            }
                        }
                        let mut listing = listings.and_then(|l| {
                            l.iter()
                                .find(|m| m.get("model").and_then(|n| n.as_str()) == Some(id))
                                .cloned()
                        });
                        if let Some(listing) = listing.as_mut() {
                            listing["model"] = serde_json::Value::String(exposed_id.clone());
                            if let Some(prefix) = gpu_set.model_prefix.as_deref()
                                && let Some(name) = listing.get_mut("name")
                                && let Some(value) = name.as_str()
                            {
                                *name = serde_json::Value::String(format!("{prefix}/{value}"));
                            }
                        }
                        new_map
                            .entry(exposed_id)
                            .or_insert_with(|| ModelEntry {
                                gpu_sets: Vec::new(),
                                info,
                                listing,
                                backend_id: id.to_string(),
                            })
                            .gpu_sets
                            .push(Arc::clone(gpu_set));
                    }
                }
                tracing::info!(gpu_set = %gpu_set.name, "discovered models");
            }
        }

        tracing::info!(
            "model map refreshed: {} model(s) across {} GPU set(s)",
            new_map.len(),
            gpu_sets.len()
        );

        self.model_map.store(Arc::new(new_map));
    }

    /// The engine behind `gpu_set` by its `/props`, for backends whose model objects don't say.
    async fn engine_from_props(&self, gpu_set: &GpuSet) -> Option<String> {
        let server = &gpu_set.servers[0];
        let mut req = self
            .client_for(gpu_set)
            .get(format!("{}/props", server.url().trim_end_matches('/')))
            .timeout(std::time::Duration::from_secs(1));
        if let Some(token) = server.token() {
            req = req.bearer_auth(token);
        }
        let props: serde_json::Value = req.send().await.ok()?.json().await.ok()?;
        props["build_info"]
            .as_str()
            .filter(|build| build.starts_with("Strata"))
            .map(|_| "Strata".to_string())
    }

    pub async fn add_discovered_host(
        &self,
        host: DiscoveredHost,
        base_url: String,
    ) -> Result<(), std::io::Error> {
        let _guard = self.registration_lock.lock().await;
        let mut hosts = self.read_discovered_hosts().await?;
        hosts.retain(|entry| entry.host != host.host || entry.port != host.port);
        hosts.push(host.clone());

        let json = serde_json::to_vec_pretty(&hosts)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let temporary_path = self.discovered_hosts_path.with_extension("json.tmp");
        tokio::fs::write(&temporary_path, json).await?;
        tokio::fs::rename(&temporary_path, &self.discovered_hosts_path).await?;

        let name = discovered_group_name(host.host, host.port);
        let mut gpu_sets = self.gpu_sets.load_full().as_ref().clone();
        gpu_sets.retain(|gpu_set| gpu_set.name != name);
        gpu_sets.push(Arc::new(GpuSet {
            name,
            servers: vec![ServerEntry::WithToken {
                url: base_url,
                token: host.api_key,
            }],
            models_path: "/models".into(),
            semaphore: Arc::new(Semaphore::new(1)),
            next_server: AtomicUsize::new(0),
            trust_invalid_tls: true,
            model_prefix: Some(host.host.to_string()),
        }));
        self.gpu_sets.store(Arc::new(gpu_sets));
        Ok(())
    }

    pub async fn read_discovered_hosts(&self) -> Result<Vec<DiscoveredHost>, std::io::Error> {
        match tokio::fs::read(&self.discovered_hosts_path).await {
            Ok(contents) => serde_json::from_slice(&contents)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    pub fn client_for(&self, gpu_set: &GpuSet) -> &reqwest::Client {
        if gpu_set.trust_invalid_tls {
            &self.registered_host_client
        } else {
            &self.http_client
        }
    }
}

fn discovered_group_name(host: IpAddr, port: u16) -> String {
    format!("discovered-{host}-{port}")
}

/// The engine that serves `model`, from the `owned_by` every engine but Strata sets. A name
/// this proxy doesn't know is returned as the backend wrote it.
fn engine_name(model: &serde_json::Value) -> Option<String> {
    let owner = model
        .get("owned_by")?
        .as_str()
        .filter(|owner| !owner.is_empty())?;
    let name = match owner.to_ascii_lowercase().as_str() {
        "legion" => "Legion",
        "llamacpp" | "llama.cpp" => "llama.cpp",
        "vllm" => "vLLM",
        "sglang" => "SGLang",
        "strata" => "Strata",
        _ => owner,
    };
    Some(name.to_string())
}

/// Engines publish the per-sequence context length under different names:
/// vLLM/sglang/Atlas use `max_model_len`, llama.cpp's router and OpenRouter use
/// `context_length`, and llama.cpp's single-model server uses `meta.n_ctx`.
/// When a backend publishes at least one of them, fill in the missing ones
/// with the same value so every client finds the field it reads. Values the
/// backend did send are never overwritten, and nothing is invented when it
/// sent none (`meta.n_ctx_train` in particular is only ever passed through).
pub fn fill_context_fields(info: &mut serde_json::Value) {
    fn positive(value: Option<&serde_json::Value>) -> Option<u64> {
        value.and_then(|v| v.as_u64()).filter(|&n| n > 0)
    }

    let Some(object) = info.as_object_mut() else {
        return;
    };
    let meta_n_ctx = object.get("meta").and_then(|meta| meta.get("n_ctx"));
    let Some(n_ctx) = positive(object.get("max_model_len"))
        .or_else(|| positive(meta_n_ctx))
        .or_else(|| positive(object.get("context_length")))
    else {
        return;
    };

    object
        .entry("max_model_len")
        .or_insert_with(|| n_ctx.into());
    object
        .entry("context_length")
        .or_insert_with(|| n_ctx.into());
    let meta = object
        .entry("meta")
        .or_insert_with(|| serde_json::Value::Object(Default::default()));
    if let Some(meta) = meta.as_object_mut() {
        meta.entry("n_ctx").or_insert_with(|| n_ctx.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn filled(mut info: serde_json::Value) -> serde_json::Value {
        fill_context_fields(&mut info);
        info
    }

    #[test]
    fn engine_comes_from_owned_by() {
        for (owner, engine) in [
            ("legion", "Legion"),
            ("llamacpp", "llama.cpp"),
            ("vllm", "vLLM"),
            ("sglang", "SGLang"),
            ("my-engine", "my-engine"),
        ] {
            let model = serde_json::json!({ "id": "m", "owned_by": owner });
            assert_eq!(engine_name(&model).as_deref(), Some(engine));
        }
        for model in [
            serde_json::json!({ "id": "m" }),
            serde_json::json!({ "id": "m", "owned_by": "" }),
            serde_json::json!({ "id": "m", "owned_by": null }),
        ] {
            assert_eq!(engine_name(&model), None);
        }
    }

    #[test]
    fn max_model_len_fills_context_length_and_meta() {
        let info = filled(json!({
            "id": "qwen",
            "object": "model",
            "max_model_len": 32768,
            "root": "Qwen/Qwen3",
            "parent": null,
            "permission": [{"id": "modelperm-qwen", "allow_sampling": true}],
        }));
        assert_eq!(info["max_model_len"], 32768);
        assert_eq!(info["context_length"], 32768);
        assert_eq!(info["meta"], json!({"n_ctx": 32768}));
        // Unrelated fields pass through untouched.
        assert_eq!(info["root"], "Qwen/Qwen3");
        assert!(info["parent"].is_null());
        assert_eq!(info["permission"][0]["id"], "modelperm-qwen");
    }

    #[test]
    fn meta_n_ctx_fills_top_level_fields_and_keeps_meta() {
        let meta = json!({
            "vocab_type": 2,
            "n_vocab": 151936,
            "n_ctx": 8192,
            "n_ctx_train": 262144,
            "n_embd": 2048,
            "n_params": 30532122624u64,
            "size": 17280000000u64,
            "ftype": 15,
        });
        let info = filled(json!({
            "id": "gemma",
            "meta": meta.clone(),
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            "capabilities": {"vision": true},
        }));
        assert_eq!(info["max_model_len"], 8192);
        assert_eq!(info["context_length"], 8192);
        assert_eq!(info["meta"], meta);
        assert_eq!(
            info["architecture"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(info["capabilities"], json!({"vision": true}));
    }

    #[test]
    fn context_length_fills_the_rest_without_n_ctx_train() {
        let info = filled(json!({"id": "m", "context_length": 4096}));
        assert_eq!(info["max_model_len"], 4096);
        assert_eq!(info["meta"], json!({"n_ctx": 4096}));
        assert!(info["meta"].get("n_ctx_train").is_none());
    }

    #[test]
    fn published_values_are_never_overwritten() {
        let info = filled(json!({
            "id": "m",
            "max_model_len": 4096,
            "context_length": 131072,
            "meta": {"n_ctx": 2048},
        }));
        assert_eq!(info["max_model_len"], 4096);
        assert_eq!(info["context_length"], 131072);
        assert_eq!(info["meta"]["n_ctx"], 2048);
    }

    #[test]
    fn nothing_is_added_without_a_context_field() {
        let original = json!({
            "id": "m",
            "object": "model",
            "meta": {"n_ctx_train": 131072},
            "capabilities": {},
        });
        assert_eq!(filled(original.clone()), original);
        // Zero, negative or non-numeric values don't count as a context length.
        let zero = json!({"id": "m", "max_model_len": 0, "context_length": "big"});
        assert_eq!(filled(zero.clone()), zero);
    }

    #[test]
    fn non_object_meta_is_left_alone() {
        let info = filled(json!({"id": "m", "max_model_len": 1024, "meta": null}));
        assert_eq!(info["context_length"], 1024);
        assert!(info["meta"].is_null());
    }
}
