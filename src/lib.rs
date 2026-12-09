use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Result, anyhow, bail};
use romaji_typo_runner::{KeyEvent, TypoCorrector};
use serde::{Deserialize, Serialize};

fn default_model_dir() -> String {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg)
            .join("keybay/plugins/typofix/models")
            .to_string_lossy()
            .into_owned();
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".local/share/keybay/plugins/typofix/models")
            .to_string_lossy()
            .into_owned();
    }
    "models".to_string()
}

fn expand_tilde(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest).to_string_lossy().into_owned();
    }
    raw.to_string()
}

#[derive(Serialize)]
struct ConfigSchema {
    plugin_id: String,
    display_name: String,
    description: Option<String>,
    fields: Vec<serde_json::Value>,
    custom_actions: Vec<serde_json::Value>,
}

#[derive(Serialize)]
struct PluginMetadata {
    id: String,
    name: String,
    version: String,
    provides: Vec<String>,
    config_schema: ConfigSchema,
}

#[derive(Serialize)]
struct NativeModuleManifest {
    plugins: Vec<PluginMetadata>,
}

fn build_manifest() -> NativeModuleManifest {
    NativeModuleManifest {
        plugins: vec![PluginMetadata {
            id: "typofix.service".into(),
            name: "Typofix Native Service".into(),
            version: "0.1.0".into(),
            provides: Vec::new(),
            config_schema: ConfigSchema {
                plugin_id: "typofix.service".into(),
                display_name: "Typofix Native Service".into(),
                description: Some("ONNX INT8 Conformer-Transducer inference service".into()),
                fields: Vec::new(),
                custom_actions: Vec::new(),
            },
        }],
    }
}

struct RunnerState {
    model_dir: String,
    threads: usize,
    corrector: Option<TypoCorrector>,
}

struct ModuleHandle {
    state: Mutex<RunnerState>,
}

fn alloc_c_string(s: String, out_ptr: *mut *mut c_char, out_len: *mut usize) {
    let bytes = s.into_bytes();
    let len = bytes.len();
    let boxed = bytes.into_boxed_slice();
    let raw = Box::into_raw(boxed) as *mut c_char;
    unsafe {
        if !out_ptr.is_null() {
            *out_ptr = raw;
        }
        if !out_len.is_null() {
            *out_len = len;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_manifest_json(
    out_ptr: *mut *mut c_char,
    out_len: *mut usize,
) -> bool {
    match serde_json::to_string(&build_manifest()) {
        Ok(json) => {
            alloc_c_string(json, out_ptr, out_len);
            true
        }
        Err(_) => false,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_create(
    _config_json: *const c_char,
    _config_len: usize,
    _err_ptr: *mut *mut c_char,
    _err_len: *mut usize,
) -> *mut c_void {
    let handle = Box::new(ModuleHandle {
        state: Mutex::new(RunnerState {
            model_dir: default_model_dir(),
            threads: 2,
            corrector: None,
        }),
    });
    Box::into_raw(handle) as *mut c_void
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_call(
    handle: *mut c_void,
    _slot_id: *const c_char,
    op: *const c_char,
    input_json: *const c_char,
    input_len: usize,
    out_ptr: *mut *mut c_char,
    out_len: *mut usize,
    err_ptr: *mut *mut c_char,
    err_len: *mut usize,
) -> c_int {
    if handle.is_null() || op.is_null() {
        alloc_c_string("null handle or op".into(), err_ptr, err_len);
        return 1;
    }
    let module = unsafe { &*(handle as *const ModuleHandle) };
    let op_str = unsafe { CStr::from_ptr(op) }.to_string_lossy();
    let input_str = if input_json.is_null() || input_len == 0 {
        "{}"
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(input_json as *const u8, input_len) };
        match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                alloc_c_string(e.to_string(), err_ptr, err_len);
                return 1;
            }
        }
    };

    match dispatch_call(module, &op_str, input_str) {
        Ok(out) => {
            alloc_c_string(out, out_ptr, out_len);
            0
        }
        Err(e) => {
            alloc_c_string(e.to_string(), err_ptr, err_len);
            2
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle as *mut ModuleHandle)) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn keybay_module_free_str(ptr: *mut c_char, len: usize) {
    if !ptr.is_null() {
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr as *mut u8, len);
            drop(Box::from_raw(slice as *mut [u8]));
        }
    }
}

#[derive(Deserialize)]
struct NativeInvokeReq {
    method: String,
    payload: String,
}

#[derive(Deserialize)]
struct JsKeyEvent {
    key: String,
    t_ms: f64,
}

#[derive(Deserialize)]
struct CorrectPayload {
    events: Vec<JsKeyEvent>,
    #[serde(default)]
    margin_tau: f32,
    #[serde(default)]
    model_dir: Option<String>,
    #[serde(default)]
    threads: Option<usize>,
}

#[derive(Serialize)]
struct CorrectResp {
    text: String,
    changed: bool,
}

fn dispatch_call(module: &ModuleHandle, op: &str, input_json: &str) -> Result<String> {
    if op != "native_invoke" {
        bail!("unsupported op '{op}' for typofix plugin");
    }
    let inv: NativeInvokeReq = serde_json::from_str(input_json)?;
    match inv.method.as_str() {
        "ping" => {
            let guard = module.state.lock().map_err(|_| anyhow!("state lock poisoned"))?;
            Ok(serde_json::json!({
                "ok": true,
                "loaded": guard.corrector.is_some(),
                "model_dir": guard.model_dir,
            })
            .to_string())
        }
        "correct" => {
            let req: CorrectPayload = serde_json::from_str(&inv.payload)?;
            if req.events.is_empty() {
                return Ok(serde_json::to_string(&CorrectResp {
                    text: String::new(),
                    changed: false,
                })?);
            }
            let model_dir = req
                .model_dir
                .filter(|s| !s.trim().is_empty())
                .map(|s| expand_tilde(&s))
                .unwrap_or_else(default_model_dir);
            let threads = req.threads.unwrap_or(2).clamp(1, 4);

            let mut events = Vec::with_capacity(req.events.len());
            let mut raw_text = String::with_capacity(req.events.len());
            for ev in &req.events {
                if let Some(ch) = ev.key.chars().next() {
                    events.push(KeyEvent {
                        key: ch,
                        t_ms: ev.t_ms,
                    });
                    raw_text.push(ch);
                }
            }
            if events.is_empty() {
                return Ok(serde_json::to_string(&CorrectResp {
                    text: String::new(),
                    changed: false,
                })?);
            }

            let mut guard = module.state.lock().map_err(|_| anyhow!("state lock poisoned"))?;
            let needs_reload = guard.corrector.is_none()
                || guard.model_dir != model_dir
                || guard.threads != threads;
            if needs_reload {
                let loaded = TypoCorrector::load(&model_dir, threads, None)?;
                guard.model_dir = model_dir;
                guard.threads = threads;
                guard.corrector = Some(loaded);
            }
            let corrector = guard.corrector.as_mut().expect("corrector initialized");
            let corrected = corrector.correct_events(&events, req.margin_tau)?;
            let changed = corrected != raw_text;
            Ok(serde_json::to_string(&CorrectResp {
                text: corrected,
                changed,
            })?)
        }
        other => bail!("unknown typofix method '{other}'"),
    }
}
