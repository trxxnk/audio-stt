"""Turn a gateway catalog item into the fields the demo may show.

The Gradio page reads ``GET /v1/models``. This module does not import Gradio,
so the same rules can be checked without starting the UI.

Weight piles are Whisper, GigaAM, and pyannote. Catalog ids share a family
when they use the same ASR pile:

- whisper: ``whisper-large-v3``, ``whisper-large-v3+pyannote``
- gigaam: ``gigaam-v3-e2e-rnnt``, ``gigaam-v3-e2e-rnnt+pyannote``
"""

from __future__ import annotations

from dataclasses import dataclass

# The gateway forces diarize on *+pyannote. The stand does not draw a checkbox.
_HIDDEN_FIELDS = frozenset({"diarize"})

_NOTES = {
    "language": "язык распознавания",
    "prompt": "контекст для декодера",
    "temperature": "температура декодера",
    "response_format": "формат ответа",
    "timestamp_granularities": "метки времени",
    "vad_filter": "отрезать тишину",
    "speaker_count": "число спикеров",
}

# Same ASR weights. Switching inside a family must not drop that pile early.
FAMILIES = {
    "whisper-large-v3": "whisper",
    "whisper-large-v3+pyannote": "whisper",
    "gigaam-v3-e2e-rnnt": "gigaam",
    "gigaam-v3-e2e-rnnt+pyannote": "gigaam",
}

@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str
    note: str
    values: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    required: bool = False


@dataclass(frozen=True)
class ModelForm:
    model_id: str
    fields: tuple[FieldSpec, ...]

    def field(self, name: str) -> FieldSpec | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None


def _note(name: str) -> str:
    return _NOTES.get(name, name)


def _transcription_params(item: dict) -> dict | None:
    for modality in item.get("output_modalities") or []:
        if isinstance(modality, dict) and modality.get("type") == "transcription":
            params = modality.get("supported_parameters") or {}
            return params if isinstance(params, dict) else {}
    return None


def _enum_values(spec: dict) -> tuple[str, ...]:
    raw = spec.get("values") or []
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(value) for value in raw)


def form_from_model(item: dict) -> ModelForm | None:
    model_id = item.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    params = _transcription_params(item)
    if params is None:
        return None
    fields: list[FieldSpec] = []
    for name, spec in params.items():
        if name in _HIDDEN_FIELDS or not isinstance(spec, dict):
            continue
        kind = str(spec.get("type") or "")
        if kind == "enum":
            values = _enum_values(spec)
            if values:
                fields.append(FieldSpec(name, "enum", _note(name), values=values))
        elif kind == "boolean":
            fields.append(FieldSpec(name, "boolean", _note(name)))
        elif kind == "range" and "min" in spec and "max" in spec:
            fields.append(
                FieldSpec(
                    name,
                    "range",
                    _note(name),
                    minimum=float(spec["min"]),
                    maximum=float(spec["max"]),
                )
            )
        elif kind == "array":
            items = spec.get("items") if isinstance(spec.get("items"), dict) else {}
            fields.append(FieldSpec(name, "array", _note(name), values=_enum_values(items)))
        elif kind == "enum_or_range":
            minimum = float(spec["min"]) if "min" in spec else None
            maximum = float(spec["max"]) if "max" in spec else None
            fields.append(
                FieldSpec(
                    name,
                    "enum_or_range",
                    _note(name),
                    values=_enum_values(spec),
                    minimum=minimum,
                    maximum=maximum,
                )
            )
        elif kind == "string":
            fields.append(FieldSpec(name, "string", _note(name)))
    return ModelForm(model_id, tuple(fields))


def forms_from_catalog(data: list) -> dict[str, ModelForm]:
    forms: dict[str, ModelForm] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        form = form_from_model(item)
        if form is not None:
            forms[form.model_id] = form
    return forms


STATE_WORDS = {
    "loading": "загружается",
    "unloading": "выгружается",
    "loaded": "загружена",
    "unloaded": "не загружена",
    "error": "ошибка",
}


def catalog_state(item: dict) -> str:
    status = item.get("status") if isinstance(item, dict) else None
    if not isinstance(status, dict):
        return "unloaded"
    value = status.get("value")
    return str(value) if isinstance(value, str) and value else "unloaded"


def component_state(item: dict, component_id: str | None) -> str:
    if component_id:
        for comp in item.get("components") or []:
            if isinstance(comp, dict) and comp.get("id") == component_id:
                return catalog_state(comp)
        if component_id == item.get("id"):
            return catalog_state(item)
        return "unloaded"
    return catalog_state(item)


def is_resident(item: dict) -> bool:
    """True when this catalog row, or one of its components, is loaded."""
    if catalog_state(item) == "loaded":
        return True
    for comp in item.get("components") or []:
        if isinstance(comp, dict) and catalog_state(comp) == "loaded":
            return True
    return False


def family_of(model_id: str) -> str | None:
    known = FAMILIES.get(model_id)
    if known:
        return known
    base = model_id.split("+", 1)[0]
    if base.startswith("whisper"):
        return "whisper"
    if base.startswith("gigaam"):
        return "gigaam"
    return None


def _is_composite(model_id: str) -> bool:
    return model_id.endswith("+pyannote")


def _row_busy(item: dict) -> bool:
    """True when this catalog id's own hold is loaded, loading, or unloading.

    Component lines are the underlying piles. Both ``*+pyannote`` rows list
    the same pyannote process, so a loaded component does not by itself make
    the other composite a resident catalog id.
    """
    return catalog_state(item) in {"loaded", "loading", "unloading"}


def others_to_unload(items: list, target_id: str) -> list[str]:
    """Catalog ids to unload before loading ``target_id``.

    1. Unload every other busy id outside the target's ASR family
       (Whisper ↔ GigaAM).
    2. Inside the family, unload ``*+pyannote`` when the target is the bare
       ASR. That public unload drops the composite hold; pyannote goes away,
       and the ASR pile goes away too unless the bare id is still held.
    3. The bare ASR stays when the target is its ``+pyannote`` sibling.
       Loading the composite adds pyannote and keeps the ASR pile.

    Composite ids come first so a family switch drops the diarization hold
    before the bare ASR hold.
    """
    target_family = family_of(target_id)
    target_composite = _is_composite(target_id)
    found: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id or model_id == target_id:
            continue
        if not _row_busy(item):
            continue
        same = target_family is not None and family_of(model_id) == target_family
        if not same:
            found.append(model_id)
            continue
        if _is_composite(model_id) and not target_composite:
            found.append(model_id)
    composites = [model_id for model_id in found if _is_composite(model_id)]
    bare = [model_id for model_id in found if not _is_composite(model_id)]
    return composites + bare


def state_word(value: str) -> str:
    return STATE_WORDS.get(value, value)


def _num(value: float) -> str:
    return f"{value:g}"


def render_parameters(form: ModelForm, state: str | None = None) -> str:
    title = f"**{form.model_id}**"
    if state:
        title += f" · {state_word(state)}"
    lines = [title]
    for field in form.fields:
        parts: list[str] = []
        if field.kind == "enum" and field.values:
            parts.append(", ".join(field.values))
        elif field.kind == "array" and field.values:
            parts.append(", ".join(field.values))
        elif field.kind == "range" and field.minimum is not None and field.maximum is not None:
            parts.append(f"{_num(field.minimum)}–{_num(field.maximum)}")
        elif field.kind == "enum_or_range":
            bits: list[str] = []
            if field.values:
                bits.append(", ".join(field.values))
            if field.minimum is not None and field.maximum is not None:
                bits.append(f"{_num(field.minimum)}–{_num(field.maximum)}")
            if bits:
                parts.append(", ".join(bits))
        if field.note:
            parts.append(field.note)
        if parts:
            lines.append(f"- `{field.name}` — {'. '.join(parts)}")
        else:
            lines.append(f"- `{field.name}`")
    return "\n".join(lines)


def choose(current: str | None, choices: tuple[str, ...] | list[str], preferred: str | None = None) -> str | None:
    options = list(choices)
    if current in options:
        return current
    if preferred in options:
        return preferred
    return options[0] if options else None
