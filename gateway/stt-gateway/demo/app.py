"""Minimal Gradio demo for stt-gateway (HF Spaces style).

Talks only to the gateway HTTP API — no direct model ports, and no load
inside ``POST /v1/audio/transcriptions``. The "Use via API" page is generated
by Gradio from this file: the click handler's ``api_description`` and the
input components. It is not the service contract (``POST /v1/audio/transcriptions``,
``GET /v1/models``).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import gradio as gr
import httpx

if __package__:
    from demo.form import (
        FieldSpec,
        ModelForm,
        catalog_state,
        choose,
        forms_from_catalog,
        others_to_unload,
        render_parameters,
        state_word,
    )
else:
    from form import (
        FieldSpec,
        ModelForm,
        catalog_state,
        choose,
        forms_from_catalog,
        others_to_unload,
        render_parameters,
        state_word,
    )

GATEWAY_URL = os.getenv("STT_GATEWAY_URL", "http://127.0.0.1:9400").rstrip("/")
DEMO_PORT = int(os.getenv("STT_DEMO_PORT", "9420") or "9420")
TIMEOUT = float(os.getenv("STT_DEMO_TIMEOUT", "600") or "600")

_MEMORY = frozenset({"loaded", "loading", "unloading"})
_HELD = frozenset({"loaded", "loading"})

# Browsers hide audioinput.deviceId until getUserMedia is allowed. Gradio drops
# those entries and shows "Микрофон не найден", so recording looks impossible.
MIC_HEAD = """
<script>
(() => {
  const devices = navigator.mediaDevices;
  if (!devices || typeof devices.enumerateDevices !== "function") return;
  const original = devices.enumerateDevices.bind(devices);
  devices.enumerateDevices = async () => {
    const list = await original();
    const inputs = list.filter((device) => device.kind === "audioinput");
    if (inputs.some((device) => device.deviceId)) return list;
    const placeholder = {
      deviceId: "default",
      kind: "audioinput",
      label: "Microphone",
      groupId: (inputs[0] && inputs[0].groupId) || "",
      toJSON() {
        return {
          deviceId: this.deviceId,
          kind: this.kind,
          label: this.label,
          groupId: this.groupId,
        };
      },
    };
    return list.filter((device) => device.kind !== "audioinput").concat([placeholder]);
  };
})();
</script>
<script>
(() => {
  // Gradio keeps playback_position from the previous clip and seeks the new
  // file there. A finished clip therefore opens at the end. The media element
  // is not always in the document, so hook the src setter itself.
  const desc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "src");
  if (!desc || !desc.set || desc.set.__rewind) return;
  const orig = desc.set;
  function setSrc(value) {
    orig.call(this, value);
    if (!(this instanceof HTMLAudioElement)) return;
    const el = this;
    const until = performance.now() + 800;
    const stuckAtEnd = () => {
      const duration = el.duration;
      if (!duration || !isFinite(duration)) return el.currentTime > 0.05;
      return el.currentTime >= Math.max(0.2, duration - 0.3);
    };
    const rewind = () => {
      if (performance.now() > until || !stuckAtEnd()) return;
      try {
        el.currentTime = 0;
      } catch (err) {}
    };
    el.addEventListener("loadedmetadata", rewind);
    el.addEventListener("loadeddata", rewind);
    el.addEventListener("durationchange", rewind);
    el.addEventListener("timeupdate", function onTime() {
      if (performance.now() > until) {
        el.removeEventListener("timeupdate", onTime);
        return;
      }
      rewind();
    });
    [0, 40, 120, 300, 600].forEach((ms) => setTimeout(rewind, ms));
    [0, 40, 120, 300, 600].forEach((ms) => setTimeout(resetSpeechCursor, ms));
  }
  setSrc.__rewind = true;
  Object.defineProperty(HTMLMediaElement.prototype, "src", {
    configurable: true,
    enumerable: desc.enumerable,
    get: desc.get,
    set: setSrc,
  });

  function visit(node, fn) {
    if (!node || !node.querySelectorAll) return;
    fn(node);
    node.querySelectorAll("*").forEach((el) => {
      if (el.shadowRoot) visit(el.shadowRoot, fn);
    });
  }
  function resetSpeechCursor() {
    visit(document, (node) => {
      node.querySelectorAll('[data-testid="waveform-Speech"]').forEach((box) => {
        box.querySelectorAll(".cursor").forEach((el) => {
          el.style.left = "0%";
        });
        box.querySelectorAll("[style*='width']").forEach((el) => {
          if (typeof el.className === "string" && el.className.includes("progress")) {
            el.style.width = "0%";
          }
        });
      });
    });
  }
})();
</script>
"""

DEMO_CSS = """
#demo-header {
  align-items: center !important;
  flex-wrap: nowrap !important;
  gap: 12px;
}
#demo-header > .block:first-child,
#demo-header > .block:first-child h1 {
  flex: 0 0 auto !important;
  width: fit-content !important;
  margin: 0 !important;
}
#demo-header > .block:last-child {
  flex: 0 0 340px !important;
  width: 340px !important;
  min-width: 340px !important;
  margin: 0 !important;
}
/* Keep HF/Gradio progress cube; drop only the orange pending border. */
.generating {
  border-color: var(--border-color-primary, transparent) !important;
  box-shadow: none !important;
}
:is(#out-text, #out-segments, #out-json) .icon-button-wrapper.top-panel {
  top: 5px !important;
  right: 12px !important;
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}
:is(#out-text, #out-segments, #out-json) .icon-button-wrapper button {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 6px;
  background: transparent !important;
  color: var(--block-label-text-color) !important;
}
:is(#out-text, #out-segments, #out-json) .icon-button-wrapper button:hover {
  background: var(--button-secondary-background-fill-hover) !important;
  color: var(--body-text-color) !important;
}
:is(#out-text, #out-segments, #out-json) .icon-button-wrapper button:focus-visible {
  outline: 2px solid var(--color-accent);
  outline-offset: 2px;
}
#out-json .cm-editor,
#out-json .cm-scroller {
  max-height: 240px !important;
}
#out-json .cm-scroller {
  overflow-y: auto !important;
}
"""

API_DESCRIPTION = (
    "Демо-клиент Gradio к stt-gateway, не контракт сервиса. "
    "Другие сервисы вызывают POST /v1/audio/transcriptions; список параметров модели — GET /v1/models. "
    "Эта страница собрана Gradio из demo/app.py. "
    "Кнопка Transcribe перед распознаванием выгружает чужую семью весов и загружает выбранную модель "
    "через публичные load / unload. Внутри POST /v1/audio/transcriptions автозагрузки нет. "
    "whisper-large-v3: language ru|en|auto, prompt, temperature 0–1, "
    "response_format json|verbose_json|text, timestamp_granularities word+segment, vad_filter. "
    "gigaam-v3-e2e-rnnt: language ru, response_format, timestamp_granularities segment. "
    "Модели *+pyannote: response_format verbose_json и speaker_count; diarize включает шлюз, отдельного флажка нет."
)

_FALLBACK_IDS = [
    "whisper-large-v3",
    "gigaam-v3-e2e-rnnt",
    "whisper-large-v3+pyannote",
    "gigaam-v3-e2e-rnnt+pyannote",
]


def fetch_catalog() -> dict[str, ModelForm]:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{GATEWAY_URL}/v1/models")
            response.raise_for_status()
            data = response.json().get("data") or []
            forms = forms_from_catalog(data)
            if forms:
                return forms
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.catalog import MODELS

        return forms_from_catalog(MODELS)
    except Exception:  # noqa: BLE001
        return {}


FORMS = fetch_catalog()


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {response.status_code}: {response.text[:800]}"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        param = err.get("param")
        suffix = f" ({param})" if param else ""
        return f"{err.get('code', 'error')}: {err.get('message', body)}{suffix}"
    return str(body)


def _model_items() -> list[dict]:
    with httpx.Client(timeout=10.0) as client:
        response = client.get(f"{GATEWAY_URL}/v1/models")
        response.raise_for_status()
        data = response.json().get("data") or []
    return [item for item in data if isinstance(item, dict)]


def _find_model(items: list[dict], model_id: str) -> dict | None:
    for item in items:
        if item.get("id") == model_id:
            return item
    return None


def _post_lifecycle(model_id: str, action: str) -> None:
    url = f"{GATEWAY_URL}/v1/models/{quote(model_id, safe='')}/{action}"
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(url)
    except httpx.RequestError as exc:
        raise RuntimeError(f"Gateway недоступен ({GATEWAY_URL}): {exc}") from exc
    # 409: this id is already loading. The poll below waits it out.
    if response.status_code == 409:
        return
    if response.status_code >= 400:
        raise RuntimeError(_error_text(response))


def _piles(item: dict) -> list[str]:
    names = [
        str(comp.get("id"))
        for comp in (item.get("components") or [])
        if isinstance(comp, dict) and comp.get("id")
    ]
    if names:
        return names
    model_id = item.get("id")
    if isinstance(model_id, str) and model_id:
        return [model_id]
    return []


def _component_values(items: list[dict], pile_id: str) -> list[str]:
    values: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        for comp in item.get("components") or []:
            if isinstance(comp, dict) and comp.get("id") == pile_id:
                values.append(catalog_state(comp))
    return values


def _held_by_other(items: list[dict], pile_id: str, ignore: str) -> bool:
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or model_id == ignore:
            continue
        if catalog_state(item) not in _HELD:
            continue
        if pile_id == model_id or pile_id in _piles(item):
            return True
    return False


def _piles_busy(items: list[dict], item: dict, model_id: str) -> bool:
    """True when a pile of this row is still in memory and nobody else holds it.

    The catalog row flips to unloaded when its hold drops, while a component
    line can still say unloading. Keep polling those piles. A pile kept by
    another loaded row (bare ASR under its +pyannote sibling) is not busy.
    """
    for pile in _piles(item):
        if _held_by_other(items, pile, model_id):
            continue
        for value in _component_values(items, pile):
            if value in _MEMORY:
                return True
    return False


def _pulse(progress, begun: float, expected: float, start: float, end: float, desc: str) -> None:
    if progress is None:
        return
    elapsed = time.monotonic() - begun
    frac = 1 - math.exp(-elapsed / max(expected, 0.1))
    value = start + (end - start) * min(frac, 0.98)
    step = max(0, min(99, int(round(value * 100))))
    progress((step, 100), desc=desc, unit="steps")


def _wait_model(
    model_id: str,
    *,
    loaded: bool,
    progress,
    desc: str,
    start: float,
    end: float,
    expected: float,
) -> None:
    """Poll until the catalog row and its unheld piles settle."""
    deadline = time.monotonic() + TIMEOUT
    begun = time.monotonic()
    last = "unloaded"
    while time.monotonic() < deadline:
        _pulse(progress, begun, expected, start, end, desc)
        items = _model_items()
        item = _find_model(items, model_id)
        if item is None:
            raise RuntimeError(f"Модель не найдена: {model_id}")
        last = catalog_state(item)
        if last == "error":
            err = (item.get("status") or {}).get("error") or "error"
            raise RuntimeError(f"{model_id}: {err}")
        if loaded and last == "loaded":
            return
        if not loaded and last == "unloaded" and not _piles_busy(items, item, model_id):
            return
        time.sleep(0.4)
    raise RuntimeError(f"{model_id}: таймаут ({state_word(last)})")


def _switch_weights(model_id: str, progress) -> None:
    """Unload conflicting resident ids, then load the one this request needs."""
    items = _model_items()
    others = others_to_unload(items, model_id)
    cursor = 0.0
    if others:
        share = 0.28 / len(others)
        for other in others:
            _post_lifecycle(other, "unload")
            _wait_model(
                other, loaded=False, progress=progress, desc=f"{other} выгружается",
                start=cursor, end=cursor + share, expected=8,
            )
            cursor += share
    current = _find_model(_model_items(), model_id)
    if current is not None and catalog_state(current) == "loaded":
        progress((92, 100), desc=f"{model_id} загружена", unit="steps")
        return
    _post_lifecycle(model_id, "load")
    _wait_model(
        model_id, loaded=True, progress=progress, desc=f"{model_id} загружается",
        start=max(cursor, 0.28), end=0.92, expected=25,
    )
    progress((92, 100), desc=f"{model_id} загружена", unit="steps")


def _refresh() -> None:
    global FORMS
    refreshed = fetch_catalog()
    if refreshed:
        FORMS = refreshed


def _parameters_view(model_id: str, form: ModelForm | None = None) -> str:
    chosen = form or FORMS.get(model_id)
    if chosen is None:
        return "Каталог моделей недоступен."
    state = None
    try:
        item = _find_model(_model_items(), model_id)
        if item is not None:
            state = catalog_state(item)
    except Exception:  # noqa: BLE001
        state = None
    return render_parameters(chosen, state)


def _speaker_choices(field: FieldSpec) -> list[str]:
    choices: list[str] = []
    for value in field.values:
        if value not in choices:
            choices.append(value)
    if field.minimum is not None and field.maximum is not None:
        for number in range(int(field.minimum), int(field.maximum) + 1):
            label = str(number)
            if label not in choices:
                choices.append(label)
    return choices


def _choose_many(current: Any, choices: list[str]) -> list[str]:
    selected: list[Any]
    if isinstance(current, str):
        selected = [part.strip() for part in current.split(",") if part.strip()]
    elif isinstance(current, (list, tuple)):
        selected = list(current)
    else:
        selected = []
    chosen = [item for item in selected if item in choices]
    return chosen or list(choices)


def _clamp(field: FieldSpec | None, value: float | None, default: float) -> float | None:
    if field is None or field.minimum is None or field.maximum is None:
        return None
    try:
        current = default if value is None else float(value)
    except (TypeError, ValueError):
        current = default
    return min(field.maximum, max(field.minimum, current))


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _grains(field: FieldSpec | None, selected: Any) -> str | None:
    if field is None:
        return None
    chosen = set(_choose_many(selected, list(field.values)))
    # _choose_many fills every value when the user cleared the group. That is
    # what we send: an empty selection still means "all supported marks".
    ordered = [value for value in field.values if value in chosen]
    if not ordered:
        return None
    return ",".join(ordered)


def _format_segments(payload: dict[str, Any]) -> str:
    segments = payload.get("segments") or []
    if not segments:
        return ""
    lines: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        speaker = segment.get("speaker")
        prefix = f"[{speaker}] " if speaker else ""
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or 0.0)
        text = (segment.get("text") or "").strip()
        lines.append(f"{prefix}{start:6.2f}–{end:6.2f}  {text}")
    return "\n".join(lines)


def _updates(
    model_id: str,
    language: str | None,
    prompt: bool | None,
    temperature: float | None,
    response_format: str | None,
    granularities: Any,
    vad_filter: bool | None,
    speaker_count: str | None,
):
    form = FORMS.get(model_id)
    if form is None:
        empty = gr.update()
        return empty, empty, empty, empty, empty, empty, empty, "Каталог моделей недоступен."

    language_field = form.field("language")
    prompt_field = form.field("prompt")
    temperature_field = form.field("temperature")
    format_field = form.field("response_format")
    grains_field = form.field("timestamp_granularities")
    vad_field = form.field("vad_filter")
    speaker_field = form.field("speaker_count")

    language_choices = list(language_field.values) if language_field else []
    format_choices = list(format_field.values) if format_field else ["json"]
    grain_choices = list(grains_field.values) if grains_field else []
    speaker_choices = _speaker_choices(speaker_field) if speaker_field else []

    language_update = gr.update(visible=False) if language_field is None else gr.update(
        visible=True,
        choices=language_choices,
        value=choose(language, language_choices, "ru"),
        info=language_field.note,
    )
    prompt_update = gr.update(visible=False) if prompt_field is None else gr.update(
        visible=True,
        value=bool(prompt),
        info=prompt_field.note,
    )
    temperature_update = gr.update(visible=False) if temperature_field is None else gr.update(
        visible=True,
        minimum=temperature_field.minimum,
        maximum=temperature_field.maximum,
        value=_clamp(temperature_field, temperature, 0.0),
        info=temperature_field.note,
    )
    format_update = gr.update(visible=False) if format_field is None else gr.update(
        visible=True,
        choices=format_choices,
        value=choose(response_format, format_choices, "verbose_json"),
        info=format_field.note,
    )
    grains_update = gr.update(visible=False) if grains_field is None else gr.update(
        visible=True,
        choices=grain_choices,
        value=_choose_many(granularities, grain_choices),
        info=grains_field.note,
    )
    vad_update = gr.update(visible=False) if vad_field is None else gr.update(
        visible=True,
        value=True if vad_filter is None else bool(vad_filter),
        info=vad_field.note,
    )
    speaker_update = gr.update(visible=False) if speaker_field is None else gr.update(
        visible=True,
        choices=speaker_choices,
        value=choose(speaker_count, speaker_choices, "auto"),
        info=speaker_field.note,
    )
    return (
        language_update,
        prompt_update,
        temperature_update,
        format_update,
        grains_update,
        vad_update,
        speaker_update,
        _parameters_view(model_id, form),
    )


def apply_model(model_id, language, prompt, temperature, response_format, granularities, vad_filter, speaker_count):
    _refresh()
    return _updates(
        model_id,
        language,
        prompt,
        temperature,
        response_format,
        granularities,
        vad_filter,
        speaker_count,
    )


def _post_transcription(path: Path, data: dict[str, str]) -> httpx.Response:
    with httpx.Client(timeout=TIMEOUT) as client:
        with path.open("rb") as handle:
            files = {"file": (path.name, handle, "application/octet-stream")}
            return client.post(
                f"{GATEWAY_URL}/v1/audio/transcriptions",
                data=data,
                files=files,
            )


def transcribe(
    audio_path: str | None,
    model: str,
    language: str,
    prompt: bool,
    temperature: float | None,
    response_format: str,
    granularities: Any,
    vad_filter: bool,
    speaker_count: str,
    progress=gr.Progress(),
):
    if not audio_path:
        return "", "", "", "Загрузите аудиофайл или запишите с микрофона.", gr.skip()
    path = Path(audio_path)
    if not path.is_file():
        return "", "", "", f"Файл не найден: {audio_path}", gr.skip()

    _refresh()
    form = FORMS.get(model)
    if form is None:
        return "", "", "", f"Неизвестная модель: {model}", gr.skip()

    started = time.monotonic()
    try:
        _switch_weights(model, progress)
    except RuntimeError as exc:
        return gr.skip(), gr.skip(), gr.skip(), str(exc), _parameters_view(model)

    format_field = form.field("response_format")
    format_choices = format_field.values if format_field else ("json",)
    fmt = choose(response_format, format_choices, "verbose_json") or "json"
    data: dict[str, str] = {"model": model, "response_format": fmt}
    if form.field("language") and language:
        data["language"] = language
    if form.field("prompt"):
        data["prompt"] = _bool_text(bool(prompt))
    rate = _clamp(form.field("temperature"), temperature, 0.0)
    if rate is not None:
        data["temperature"] = f"{rate:g}"
    grains = _grains(form.field("timestamp_granularities"), granularities)
    if grains:
        data["timestamp_granularities"] = grains
    if form.field("vad_filter"):
        data["vad_filter"] = _bool_text(bool(vad_filter))
    if form.field("speaker_count") and speaker_count:
        data["speaker_count"] = str(speaker_count)

    progress(None)
    try:
        response = _post_transcription(path, data)
    except (httpx.RequestError, OSError) as exc:
        return "", "", "", f"Ошибка запроса ({GATEWAY_URL}): {exc}", _parameters_view(model)

    elapsed = time.monotonic() - started
    if response.status_code >= 400:
        return "", "", "", _error_text(response), _parameters_view(model)

    note = f"done | {elapsed:.1f}s"
    if fmt == "text" or "json" not in (response.headers.get("content-type") or ""):
        if fmt == "text":
            body = response.text
            return body, "", body, note, _parameters_view(model)
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001
        body = response.text
        return body, "", body, note, _parameters_view(model)
    if not isinstance(payload, dict):
        body = response.text
        return body, "", body, note, _parameters_view(model)
    text = str(payload.get("text") or "")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    return text, _format_segments(payload), raw, note, _parameters_view(model)


def _initial(name: str) -> FieldSpec | None:
    form = FORMS.get(_INITIAL_MODEL)
    if form is None:
        return None
    return form.field(name)


_MODEL_IDS = list(FORMS) or list(_FALLBACK_IDS)
_INITIAL_MODEL = "whisper-large-v3" if "whisper-large-v3" in FORMS else _MODEL_IDS[0]
_INITIAL_FORM = FORMS.get(_INITIAL_MODEL)
_LANGUAGE = _initial("language")
_PROMPT = _initial("prompt")
_TEMPERATURE = _initial("temperature")
_FORMAT = _initial("response_format")
_GRAINS = _initial("timestamp_granularities")
_VAD = _initial("vad_filter")
_SPEAKER = _initial("speaker_count")

with gr.Blocks(title="audio-stt demo") as demo:
    with gr.Row(elem_id="demo-header"):
        gr.Markdown("# audio-stt demo", scale=0)
        model = gr.Dropdown(
            choices=_MODEL_IDS,
            value=_INITIAL_MODEL,
            show_label=False,
            container=False,
            scale=0,
            min_width=340,
            elem_id="demo-model",
        )
    parameters = gr.Markdown(
        render_parameters(_INITIAL_FORM) if _INITIAL_FORM else "Каталог моделей недоступен."
    )
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            language = gr.Dropdown(
                label="language",
                choices=list(_LANGUAGE.values) if _LANGUAGE else [],
                value=choose("ru", _LANGUAGE.values, "ru") if _LANGUAGE else None,
                info=_LANGUAGE.note if _LANGUAGE else None,
                visible=_LANGUAGE is not None,
            )
            prompt = gr.Checkbox(
                label="prompt",
                value=False,
                info=_PROMPT.note if _PROMPT else None,
                visible=_PROMPT is not None,
            )
            temperature = gr.Slider(
                label="temperature",
                minimum=_TEMPERATURE.minimum if _TEMPERATURE and _TEMPERATURE.minimum is not None else 0,
                maximum=_TEMPERATURE.maximum if _TEMPERATURE and _TEMPERATURE.maximum is not None else 1,
                value=0,
                step=0.05,
                info=_TEMPERATURE.note if _TEMPERATURE else None,
                visible=_TEMPERATURE is not None,
            )
            response_format = gr.Dropdown(
                label="response_format",
                choices=list(_FORMAT.values) if _FORMAT else ["json"],
                value=choose("verbose_json", _FORMAT.values, "verbose_json") if _FORMAT else "json",
                info=_FORMAT.note if _FORMAT else None,
                visible=_FORMAT is not None,
            )
            granularities = gr.CheckboxGroup(
                label="timestamp_granularities",
                choices=list(_GRAINS.values) if _GRAINS else [],
                value=list(_GRAINS.values) if _GRAINS else [],
                info=_GRAINS.note if _GRAINS else None,
                visible=_GRAINS is not None,
            )
            vad_filter = gr.Checkbox(
                label="vad_filter",
                value=True,
                info=_VAD.note if _VAD else None,
                visible=_VAD is not None,
            )
            speaker_count = gr.Dropdown(
                label="speaker_count",
                choices=_speaker_choices(_SPEAKER) if _SPEAKER else ["auto"],
                value="auto",
                info=_SPEAKER.note if _SPEAKER else None,
                visible=_SPEAKER is not None,
            )
            btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            out_status = gr.Textbox(
                label="Status",
                lines=2,
                buttons=[],
                elem_id="out-status",
            )
            out_text = gr.Textbox(
                label="Text",
                lines=8,
                buttons=["copy"],
                elem_id="out-text",
            )
            out_segments = gr.Textbox(
                label="Segments",
                lines=12,
                buttons=["copy"],
                elem_id="out-segments",
            )
            out_json = gr.Code(
                label="Raw JSON",
                language="json",
                lines=10,
                max_lines=10,
                buttons=["copy"],
                elem_id="out-json",
            )

    _FORM_OUTPUTS = [
        language,
        prompt,
        temperature,
        response_format,
        granularities,
        vad_filter,
        speaker_count,
        parameters,
    ]
    _FORM_INPUTS = [model, language, prompt, temperature, response_format, granularities, vad_filter, speaker_count]
    demo.load(
        apply_model,
        inputs=_FORM_INPUTS,
        outputs=_FORM_OUTPUTS,
        api_visibility="undocumented",
        show_progress="hidden",
    )
    model.change(
        apply_model,
        inputs=_FORM_INPUTS,
        outputs=_FORM_OUTPUTS,
        api_visibility="undocumented",
        show_progress="hidden",
    )
    btn.click(
        fn=transcribe,
        inputs=[audio, model, language, prompt, temperature, response_format, granularities, vad_filter, speaker_count],
        outputs=[out_text, out_segments, out_json, out_status, parameters],
        api_description=API_DESCRIPTION,
        show_progress="full",
        show_progress_on=out_status,
    )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=DEMO_PORT,
        share=False,
        css=DEMO_CSS,
        head=MIC_HEAD,
    )
