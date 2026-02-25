# LiveKit Voice Agent

A Python voice agent that joins a LiveKit room, listens to speech, echoes it back via TTS, handles interruptions, and prompts the user after prolonged silence.

## Features

| Requirement | Implementation |
|---|---|
| STT → Response → TTS | Deepgram STT → OpenAI LLM → OpenAI TTS via `VoiceAssistant` pipeline |
| No overlap / interruptions | Silero VAD built into `VoiceAssistant`; TTS cancelled on speech onset |
| Silence reminder (20 s) | Background `asyncio` task; one-shot `agent.say()`, no looping |

## How No-Overlap Works

`VoiceAssistant` uses **Silero VAD** to continuously monitor the incoming audio track. The internal state machine is:

```
IDLE → LISTENING → THINKING → SPEAKING → IDLE
                     ↑___________↑  (user speaks → interrupt TTS → back to LISTENING)
```

When VAD detects speech onset while the agent is in the `SPEAKING` state, the current TTS playback is **immediately cancelled** and the agent transitions back to `LISTENING`. This is handled by the SDK internals; `allow_interruptions=True` (the default) enables it.

## How Silence Handling Works

A lightweight background `asyncio` coroutine (`silence_monitor`) polls every second. It compares `time.time()` against `last_speech_ref["time"]`, which is updated in the `user_speech_committed` event handler every time the user finishes a sentence. If the gap exceeds **20 seconds** and no reminder has been sent yet, it calls `agent.say()` once. A `reminder_sent` flag prevents looping.

## Dev Setup

Clone the repository and install dependencies to a virtual environment:

```console
uv sync
```

Sign up for [LiveKit Cloud](https://cloud.livekit.io/) then set up the environment by copying `.env.example` to `.env.local` and filling in the required keys:

- `LIVEKIT_URL`
- `LIVEKIT_API_KEY`
- `LIVEKIT_API_SECRET`

You can load the LiveKit environment automatically using the [LiveKit CLI](https://docs.livekit.io/home/cli/cli-setup):

```bash
lk cloud auth
lk app env -w -d .env.local
```

## Run the Agent

Before your first run, download the required local models (Silero VAD and the LiveKit turn detector):

```console
uv run python src/agent.py download-files
```

To speak to your agent directly in your terminal:

```console
uv run python src/agent.py console
```

To run the agent for use with a frontend or telephony:

```console
uv run python src/agent.py dev
```

## Run tests

This project includes a complete suite of evals, based on the LiveKit Agents [testing & evaluation framework](https://docs.livekit.io/agents/build/testing/). To run them, use `pytest`.

```bash
uv run pytest
```

## Project Structure

```
.
├── src/
│   └── agent.py          # Main agent entrypoint
├── tests/
│   └── test_agent.py     # Behavioral tests
├── pyproject.toml
├── .env.example
└── README.md
```
