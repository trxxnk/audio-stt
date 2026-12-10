# STT Gateway API — Contract v0.1

Локальный OpenAI-совместимый speech-to-text gateway.  
Ориентиры: OpenAI Audio Transcriptions, OpenRouter `/audio/transcriptions`, внутренний AI Hub.

**Scope v0.1:** file / URL / base64 → текст (+ сегменты, слова, diarize).  
**Вне scope:** realtime WebSocket, summarization/sentiment, DOCX-экспорт (это хаб).

Соседние репозитории развиваются вместе с этим: [`../../audio-tts`](../../audio-tts) (тот же каркас gateway + model servers) и [`../../ai-hub`](../../ai-hub) (продуктовый клиент). Общий приём — lifecycle, форма ошибок, health, capabilities, образы cpu/cuda — переносится в TTS и фиксируется здесь и в [`../../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`](../../ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md). Хаб вызывает только то, что описано в этом контракте и отдаёт `stt-gateway` (`backend/app/adapters/stt.py`, страницы Транскрибация и Монитор).

Base URL (пример): `http://<host>:9400`

Префикс путей: `/v1` (как OpenAI SDK `base_url=.../v1`).

---

## 1. Методы

| Method | Path | Назначение |
|--------|------|------------|
| `GET` | `/health` | Liveness / readiness |
| `GET` | `/v1/models` | Список STT-моделей + capabilities |
| `GET` | `/v1/models/{model_id}` | Паспорт одной модели |
| `POST` | `/v1/audio/transcriptions` | Транскрибация |

`model_id` в path: URL-encoded slug (`whisper-large-v3`, `whisper-large-v3%2Bpyannote`).

---

## 2. `GET /health`

```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

`status`: `ok` \| `degraded` \| `error`.

---

## 3. Каталог моделей

### `GET /v1/models`

```json
{
  "object": "list",
  "data": [
    {
      "id": "whisper-large-v3",
      "object": "model",
      "created": 0,
      "owned_by": "ats-stt-service",
      "name": "Whisper Large V3 (faster-whisper)",
      "description": "File ASR, Russian default, segment timestamps.",
      "input_modalities": [{ "type": "audio" }],
      "output_modalities": [
        {
          "type": "transcription",
          "supported_parameters": {
            "language": { "type": "enum", "values": ["ru", "en", "auto"] },
            "prompt": { "type": "boolean" },
            "temperature": { "type": "range", "min": 0, "max": 1 },
            "response_format": {
              "type": "enum",
              "values": ["json", "verbose_json", "text"]
            },
            "timestamp_granularities": {
              "type": "array",
              "items": { "type": "enum", "values": ["word", "segment"] }
            },
            "vad_filter": { "type": "boolean" }
          }
        }
      ]
    },
    {
      "id": "whisper-large-v3+pyannote",
      "object": "model",
      "owned_by": "stt-gateway",
      "name": "Whisper + pyannote diarization",
      "input_modalities": [{ "type": "audio" }],
      "output_modalities": [
        {
          "type": "transcription",
          "supported_parameters": {
            "language": { "type": "enum", "values": ["ru", "en", "auto"] },
            "response_format": {
              "type": "enum",
              "values": ["json", "verbose_json"]
            },
            "timestamp_granularities": {
              "type": "array",
              "items": { "type": "enum", "values": ["segment", "word"] }
            },
            "diarize": { "type": "boolean" },
            "speaker_count": {
              "type": "enum_or_range",
              "values": ["auto"],
              "min": 1,
              "max": 8
            },
            "keyterms": { "type": "array", "max_items": 100 }
          }
        }
      ]
    }
  ]
}
```

### Типы `supported_parameters`

| type | Смысл |
|------|--------|
| `boolean` | параметр принимается (true/false) |
| `enum` | только `values` |
| `range` | число `min`..`max` |
| `array` | список; опционально `items`, `max_items` |
| `enum_or_range` | `auto` и/или число в диапазоне (для `speaker_count`) |
| `string` | свободная строка (например длинный `prompt`) |

**Правило:** отсутствие ключа в `supported_parameters` = параметр **не поддерживается**.  
Клиент не должен его слать. Gateway в strict-режиме отвечает **400**.

### `GET /v1/models/{model_id}`

Тот же объект, что элемент `data[]`, либо 404.

У каждой модели в каталоге есть `status`: `value` (`unloaded|loading|loaded|unloading|error`), `started_at`, `ready_at`, `error`, `device`. У композитов (`*+pyannote`) ещё `components[]` со статусом ASR и `pyannote-diarization`. Контракт load/unload — `ai-hub/docs/MODEL_LIFECYCLE_CONTRACT.md`. Тело `POST /v1/models/{id}/load|unload` пустое. Незагруженная модель на транскрибации отвечает **409** `model_not_loaded`.

---

## 4. `POST /v1/audio/transcriptions`

### 4.1 Content types

1. **`multipart/form-data`** (основной для LAN / OpenAI SDK)  
2. **`application/json`** с `input_audio` (base64 или URL) — опционально в v0.1, желательно

### 4.2 Поля запроса

| Поле | Обяз. | Тип | Зачем |
|------|-------|-----|--------|
| `model` | да | string | id из каталога |
| `file` | да* | file | аудио/видео (*multipart; иначе `input_audio`) |
| `input_audio` | да* | object | JSON: `{ data, format }` base64 или `{ url }` |
| `language` | нет | string | ISO-639-1 или `auto` |
| `prompt` | нет | string | контекст / словарь |
| `temperature` | нет | number | декодер |
| `response_format` | нет | string | `json` (default) \| `verbose_json` \| `text` |
| `timestamp_granularities` | нет | string[] | `segment`, `word` (можно несколько) |
| `diarize` | нет | bool | разметка спикеров |
| `speaker_count` | нет | `auto` \| int | подсказка diarize-пайплайну |
| `keyterms` | нет | string[] | bias по терминам/именам |
| `vad_filter` | нет | bool | отрезать тишину (Whisper и аналоги) |

\* Ровно один источник аудио: `file` или `input_audio`.

### 4.3 Ответ

#### `response_format=json` (default)

```json
{
  "text": "полный текст",
  "model": "whisper-large-v3",
  "usage": { "seconds": 186.5 }
}
```

#### `response_format=verbose_json`

```json
{
  "task": "transcribe",
  "language": "ru",
  "duration": 186.5,
  "text": "полный текст",
  "model": "whisper-large-v3+pyannote",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 5.5,
      "text": "Добрый день!",
      "speaker": "SPEAKER_00"
    }
  ],
  "words": [
    {
      "word": "Добрый",
      "start": 0.0,
      "end": 0.4,
      "speaker": "SPEAKER_00"
    }
  ],
  "speakers": [
    { "id": "SPEAKER_00", "label": null }
  ],
  "usage": { "seconds": 186.5 }
}
```

| Поле ответа | Когда | Зачем |
|-------------|-------|--------|
| `text` | всегда | минимум для любого клиента |
| `model` | рекомендуется | что реально отработало |
| `language` / `duration` / `task` | verbose | метаданные |
| `segments` | verbose + model умеет | реплики / таймкоды |
| `words` | verbose + запросили `word` | word-level |
| `speakers` | diarize | справочник для UI (LAN-удобство; у OpenRouter часто только labels на word/segment) |
| `usage.seconds` | по возможности | метрики; без billing |

#### `response_format=text`

Тело: `text/plain` с сырым текстом **или** JSON `{"text":"..."}` — зафиксировать в реализации одно поведение и не менять.  
Рекомендация v0.1: **`text/plain; charset=utf-8`**.

### 4.4 Diarize

- `diarize=true` только если в capabilities есть `diarize`.  
- Требует `response_format=verbose_json` (иначе 400).  
- Спикеры: `speaker` (string label вроде `SPEAKER_00`) на `segments` / `words`.  
- `speaker_count`: только если объявлен в capabilities; иначе 400.

---

## 5. Ошибки

Единый JSON:

```json
{
  "error": {
    "message": "Model whisper-large-v3 does not support diarize",
    "type": "invalid_request_error",
    "code": "unsupported_parameter",
    "param": "diarize"
  }
}
```

| code | HTTP | Когда |
|------|------|--------|
| `unsupported_parameter` | 400 | параметр не в capabilities |
| `missing_parameter` | 400 | нет `model` / аудио / required поля |
| `invalid_parameter` | 400 | значение вне enum/range |
| `model_not_found` | 404 | неизвестный `model` |
| `backend_unavailable` | 502/503 | контейнер модели недоступен |

**Strict (default):** unsupported → 400.  
**Soft** (`STRICT=false`): можно игнорировать + `warnings[]` в ответе — только для отладки, не для прод-контракта клиентов.

---

## 6. Требования к model-backend (за gateway)

Контейнер модели может иметь любой native API. Адаптер gateway обязан обеспечить контракт выше.

Минимум для подключения новой модели:

1. Запись в каталог с честным `supported_parameters`.  
2. Адаптер: STTRequest → native → STTResponse.  
3. Health upstream (для `degraded`).

Рекомендуемый native стиль (не обязателен): `POST /v1/audio/transcriptions` с тем же shape — тогда адаптер почти passthrough.

---

## 7. Совместимость с AI Hub / ATS

| Клиент сегодня | Что шлёт | Что ждать от gateway |
|----------------|----------|----------------------|
| `ats-asteriks/stt-service` consumers | `file`, `language`, `model` | `{ "text": "..." }` |
| AI Hub `STT_API_URL` | `file`, `model` | `{ "text": "..." }` |
| AI Hub UI diarize/speakers | пока не прокидывает | после интеграции: `diarize`, `speaker_count`, verbose |

---

## 8. Вне v0.1 (явно)

- Realtime / WebSocket streaming ASR  
- `translate` endpoint  
- SRT/VTT как `response_format` (можно добавить в v0.2 без ломки json/verbose_json)  
- Entity detection, sentiment, summary  

---

## 9. История

| Версия | Дата | Изменение |
|--------|------|-----------|
| 0.1 | 2026-12-04 | Первый контракт: file STT + capabilities + diarize/keyterms/timestamps |
