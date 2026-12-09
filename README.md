# keybay-typofix

Real-time raw-keystroke romaji typo correction middleware plugin for Keybay (`raw_key` + `keymap` hooks).

Uses a bundled lightweight Rust CPU runner (`crates/romaji-typo-runner`) backed by ONNX Runtime (`libonnxruntime.so`) and an INT8 Conformer-Transducer model.

## Layout

- `keybay-plugin.toml` — plugin manifest (`plugins/mw-typofix.ts` + native `cdylib`)
- `plugins/mw-typofix.ts` — middleware hooking `raw_key` (timestamps) and `keymap` (`InputChar` rewriting)
- `src/lib.rs` — Keybay Native Module ABI v1 bridge (`typofix.service`)
- `crates/romaji-typo-runner/` — self-contained CPU ONNX INT8 RNN-T inference library

## Build & Install

```bash
cargo build --release
```

Place the plugin directory under `~/.local/share/keybay/plugins/typofix/` (or any directory listed in `runtime.plugin_dirs`), and place your exported ONNX model files (`encoder_int8.onnx`, `predictor_fp32.onnx`, `joint_out.bin`, `metadata.json`) in `~/.local/share/keybay/plugins/typofix/models/` (or set `model_dir` in config).

If `libonnxruntime.so` is not installed system-wide, set `ORT_DYLIB_PATH` or symlink it to `~/.local/share/keybay/plugins/typofix/libonnxruntime.so`.

## Config (`~/.config/keybay/config.toml`)

```toml
[middlewares]
raw_key = ["typofix.middleware"]
keymap = ["typofix.middleware"]

[plugins."typofix.middleware"]
enabled = true
margin_tau = 0.0
min_chars = 3
correct_on_convert_only = false
use_timing = true
threads = 2
model_dir = "~/.local/share/keybay/plugins/typofix/models"
```
