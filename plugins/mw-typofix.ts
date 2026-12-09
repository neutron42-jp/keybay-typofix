// Standalone Keybay middleware plugin types (no direct dependency on keybay-core)
interface RawKeyEvent {
  keysym: number;
  keycode: number;
  isRelease: boolean;
  isRepeat: boolean;
  timestampMs: number;
  utf8: string;
}

interface PreeditBuffer {
  raw: string;
  text: string;
  cursor_char: number;
}

interface StateSnapshot {
  session_id: number;
  phase: 'Idle' | 'Composing' | 'Converting';
  mode: string | { Custom: string };
  preedit: PreeditBuffer;
}

type Intent = { type: string; text?: string; [k: string]: unknown };
type KeymapAction =
  | { type: 'PassThrough' }
  | { type: 'Consumed'; intents: Intent[] };

interface HostContext {
  readonly config: Record<string, unknown>;
  log(level: 'trace' | 'debug' | 'info' | 'warn' | 'error', message: string): void;
  nativeCall(serviceId: string, method: string, payloadJson: string): string;
}

interface MiddlewarePlugin {
  onRawKey?(key: RawKeyEvent, state: StateSnapshot): RawKeyEvent;
  onKeymap?(action: KeymapAction, state: StateSnapshot): KeymapAction;
}

export const manifest = {
  id: 'typofix.middleware',
  name: 'Typofix (Romaji Typo Corrector)',
  version: '0.1.0',
  provides: [],
  hooks: ['raw_key', 'keymap'],
  defaultPriority: 100,
  configSchema: {
    plugin_id: 'typofix.middleware',
    display_name: 'Typofix (Romaji Typo Corrector)',
    description:
      'Corrects raw romaji keystroke typos between Keymap and Preedit using the local Conformer-Transducer INT8 model',
    fields: [
      {
        key: 'enabled',
        label: 'Enable Typo Correction',
        description: 'Toggle real-time romaji typo correction on or off',
        spec: { kind: 'toggle', default: true },
      },
      {
        key: 'margin_tau',
        label: 'Safety Margin (tau)',
        description:
          '-1.0 = greedy (fastest), 0.0 = balanced (<1% overcorrection), 1.0-2.5 = conservative',
        spec: { kind: 'float_range', min: -1.0, max: 5.0, step: 0.25, default: 0.0 },
      },
      {
        key: 'min_chars',
        label: 'Minimum Keystrokes',
        description: 'Minimum number of keystrokes before running correction',
        spec: { kind: 'int_range', min: 2, max: 12, step: 1, default: 3 },
      },
      {
        key: 'correct_on_convert_only',
        label: 'Correct on Convert Only',
        description: 'Wait until Space/Tab conversion instead of correcting on every keystroke',
        spec: { kind: 'toggle', default: false },
      },
      {
        key: 'use_timing',
        label: 'Use Real Keystroke Timing',
        description: 'Feed real inter-key intervals (dt) to the model; disable to use fixed 110ms spacing',
        spec: { kind: 'toggle', default: true },
      },
      {
        key: 'threads',
        label: 'CPU Threads',
        description: 'ONNX Runtime intra-op threads (1-4)',
        spec: { kind: 'int_range', min: 1, max: 4, step: 1, default: 2 },
      },
      {
        key: 'model_dir',
        label: 'ONNX Model Directory',
        description: 'Directory containing encoder_int8.onnx, predictor_fp32.onnx, joint_out.bin, metadata.json',
        spec: {
          kind: 'text',
          default: '~/.local/share/keybay/plugins/typofix/models',
        },
      },
    ],
  },
};

interface KeyStroke {
  key: string;
  t_ms: number;
}

interface SessionBuf {
  events: KeyStroke[];
  lastApplied: string;
  lastRawTsMs: number;
  disabledUntilClear: boolean;
  dirty: boolean;
}

const RESET_INTENTS = new Set<string>([
  'CommitAll',
  'CommitFirstSegment',
  'CommitRaw',
  'CommitText',
  'Cancel',
  'ClearAll',
  'ImeOff',
  'ImeToggle',
  'SetMode',
  'Undo',
  'Reconvert',
]);

const DISABLE_UNTIL_CLEAR_INTENTS = new Set<string>([
  'Backspace',
  'Delete',
  'MoveCursor',
  'CursorHome',
  'CursorEnd',
]);

function isJapaneseMode(mode: StateSnapshot['mode']): boolean {
  return mode === 'Hiragana' || mode === 'Katakana' || mode === 'HalfKatakana';
}

function isPrintableAsciiChar(s: string): boolean {
  if (s.length !== 1) return false;
  const code = s.charCodeAt(0);
  return code >= 0x21 && code <= 0x7e;
}

export function apply(ctx: HostContext): MiddlewarePlugin {
  const enabled = ctx.config.enabled !== false;
  const marginTau = Number(ctx.config.margin_tau ?? 0.0);
  const minChars = Math.max(2, Math.min(12, Number(ctx.config.min_chars ?? 3)));
  const convertOnly = Boolean(ctx.config.correct_on_convert_only ?? false);
  const useTiming = ctx.config.use_timing !== false;
  const threads = Math.max(1, Math.min(4, Number(ctx.config.threads ?? 2)));
  const modelDir = String(
    ctx.config.model_dir ?? '~/.local/share/keybay/plugins/typofix/models',
  );

  const sessions = new Map<number, SessionBuf>();
  let syntheticClockMs = 0;

  function getBuf(sessionId: number): SessionBuf {
    let buf = sessions.get(sessionId);
    if (!buf) {
      buf = {
        events: [],
        lastApplied: '',
        lastRawTsMs: 0,
        disabledUntilClear: false,
        dirty: false,
      };
      sessions.set(sessionId, buf);
    }
    return buf;
  }

  function resetBuf(buf: SessionBuf): void {
    buf.events = [];
    buf.lastApplied = '';
    buf.disabledUntilClear = false;
    buf.dirty = false;
  }

  function runCorrection(events: KeyStroke[]): string | null {
    try {
      const respRaw = ctx.nativeCall(
        'typofix',
        'correct',
        JSON.stringify({
          events,
          margin_tau: marginTau,
          model_dir: modelDir,
          threads,
        }),
      );
      const parsed = JSON.parse(respRaw) as { text?: string };
      return typeof parsed.text === 'string' && parsed.text.length > 0 ? parsed.text : null;
    } catch (err) {
      ctx.log('warn', `typofix nativeCall failed: ${String(err)}`);
      return null;
    }
  }

  return {
    onRawKey(key: RawKeyEvent, state: StateSnapshot): RawKeyEvent {
      if (!enabled || key.isRelease) {
        return key;
      }
      const buf = getBuf(state.session_id);
      if (useTiming && key.timestampMs > 0) {
        buf.lastRawTsMs = key.timestampMs;
      } else {
        syntheticClockMs += 110;
        buf.lastRawTsMs = syntheticClockMs;
      }
      return key;
    },

    onKeymap(action: KeymapAction, state: StateSnapshot): KeymapAction {
      if (!enabled || action.type !== 'Consumed' || action.intents.length === 0) {
        return action;
      }

      const buf = getBuf(state.session_id);
      const isEmptyPreedit = state.preedit.text.length === 0 && state.preedit.raw.length === 0;
      if (state.phase === 'Idle' || isEmptyPreedit) {
        resetBuf(buf);
      }

      if (!isJapaneseMode(state.mode)) {
        resetBuf(buf);
        return action;
      }

      if (action.intents.length === 1) {
        const intent = action.intents[0];

        if (RESET_INTENTS.has(intent.type)) {
          resetBuf(buf);
          return action;
        }

        if (DISABLE_UNTIL_CLEAR_INTENTS.has(intent.type)) {
          buf.events = [];
          buf.lastApplied = '';
          buf.disabledUntilClear = true;
          buf.dirty = false;
          return action;
        }

        if (
          convertOnly &&
          (intent.type === 'StartConvert' || intent.type === 'PredictAndConvert')
        ) {
          if (!buf.disabledUntilClear && buf.dirty && buf.events.length >= minChars) {
            const corrected = runCorrection(buf.events);
            buf.dirty = false;
            if (corrected && corrected !== buf.lastApplied) {
              buf.lastApplied = corrected;
              return {
                type: 'Consumed',
                intents: [
                  { type: 'ClearAll' },
                  { type: 'InputChar', text: corrected },
                  intent,
                ],
              };
            }
          }
          return action;
        }

        if (intent.type === 'InputChar') {
          if (state.phase === 'Converting') {
            resetBuf(buf);
          }
          if (buf.disabledUntilClear) {
            return action;
          }
          const ch = intent.text;
          const atEnd = state.preedit.cursor_char >= Array.from(state.preedit.text).length;
          if (!atEnd || !isPrintableAsciiChar(ch)) {
            buf.disabledUntilClear = true;
            buf.events = [];
            buf.lastApplied = '';
            return action;
          }

          const ts = buf.lastRawTsMs > 0 ? buf.lastRawTsMs : (syntheticClockMs += 110);
          buf.events.push({ key: ch, t_ms: ts });
          buf.dirty = true;
          const naive = buf.lastApplied + ch;

          if (convertOnly || buf.events.length < minChars) {
            buf.lastApplied = naive;
            return action;
          }

          const corrected = runCorrection(buf.events);
          buf.dirty = false;
          if (corrected && corrected !== naive) {
            buf.lastApplied = corrected;
            return {
              type: 'Consumed',
              intents: [
                { type: 'ClearAll' },
                { type: 'InputChar', text: corrected },
              ],
            };
          }
          buf.lastApplied = naive;
          return action;
        }
      } else {
        for (const it of action.intents as Intent[]) {
          if (RESET_INTENTS.has(it.type) || DISABLE_UNTIL_CLEAR_INTENTS.has(it.type)) {
            resetBuf(buf);
            break;
          }
        }
      }

      return action;
    },
  };
}
