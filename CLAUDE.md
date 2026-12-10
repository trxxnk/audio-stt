# CLAUDE.md

Инструкции для агентов в этом репозитории: **[AGENTS.md](./AGENTS.md)**.

Кратко: monorepo STT (`stt-gateway` + whisper / gigaam / pyannote + diarize pipeline), зеркало [`../audio-tts`](../audio-tts), клиент — [`../ai-hub`](../ai-hub). Контракт — `docs/STT_CONTRACT_v0.1.md`, CPU/CUDA — `docs/RUNTIME.md`. Меняя поведение, обнови контракт и проверь, что соседний стек и хаб его поддерживают (см. AGENTS).
