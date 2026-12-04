from __future__ import annotations

from typing import Any

from app import config
from app.catalog import supported_params
from stt_common.errors import raise_api_error
from stt_common.forms import parse_bool, parse_float, parse_int_or_auto, parse_list


def _check_param(name: str, present: bool, caps: dict[str, Any], model_id: str) -> None:
    if not present:
        return
    if name not in caps and config.STRICT:
        raise_api_error(
            400,
            f"Model {model_id} does not support {name}",
            code="unsupported_parameter",
            param=name,
        )


def validate_request(
    model: dict[str, Any],
    *,
    language: str | None,
    prompt: str | None,
    temperature: str | None,
    response_format: str | None,
    timestamp_granularities: str | None,
    diarize: str | None,
    speaker_count: str | None,
    vad_filter: str | None,
    keyterms: str | None,
) -> dict[str, Any]:
    mid = model["id"]
    caps = supported_params(model)

    grains = parse_list(timestamp_granularities)
    want_diarize = parse_bool(diarize, default=("diarize" in caps and model.get("backend") == "pipeline"))
    # Explicit false stays false
    if diarize is not None and str(diarize).strip() != "":
        want_diarize = parse_bool(diarize, False)

    _check_param("language", language is not None and language != "", caps, mid)
    _check_param("prompt", prompt is not None and prompt != "", caps, mid)
    _check_param("temperature", temperature is not None and temperature != "", caps, mid)
    _check_param("timestamp_granularities", bool(grains), caps, mid)
    _check_param("diarize", diarize is not None and str(diarize).strip() != "", caps, mid)
    _check_param("speaker_count", speaker_count is not None and str(speaker_count).strip() != "", caps, mid)
    _check_param("vad_filter", vad_filter is not None and str(vad_filter).strip() != "", caps, mid)
    _check_param("keyterms", keyterms is not None and str(keyterms).strip() != "", caps, mid)

    fmt = (response_format or "json").strip().lower()
    rf_cap = caps.get("response_format")
    if rf_cap and fmt not in (rf_cap.get("values") or []):
        if config.STRICT:
            raise_api_error(
                400,
                f"Invalid response_format for {mid}: {fmt}",
                code="invalid_parameter",
                param="response_format",
            )

    if want_diarize:
        if "diarize" not in caps:
            raise_api_error(
                400,
                f"Model {mid} does not support diarize",
                code="unsupported_parameter",
                param="diarize",
            )
        if fmt != "verbose_json":
            raise_api_error(
                400,
                "diarize requires response_format=verbose_json",
                code="invalid_parameter",
                param="response_format",
            )

    spk = parse_int_or_auto(speaker_count, "auto")
    if speaker_count is not None and str(speaker_count).strip() != "" and "speaker_count" in caps:
        sc = caps["speaker_count"]
        if spk != "auto":
            if not isinstance(spk, int) or spk < int(sc.get("min", 1)) or spk > int(sc.get("max", 8)):
                raise_api_error(
                    400,
                    f"speaker_count out of range for {mid}",
                    code="invalid_parameter",
                    param="speaker_count",
                )

    return {
        "language": language,
        "prompt": prompt,
        "temperature": parse_float(temperature),
        "response_format": fmt,
        "timestamp_granularities": grains,
        "diarize": want_diarize,
        "speaker_count": spk,
        "vad_filter": parse_bool(vad_filter, True) if vad_filter is not None else None,
        "keyterms": parse_list(keyterms),
    }
