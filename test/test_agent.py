"""
LiveKit Voice Agent
===================

Architecture Overview
---------------------
This agent uses the LiveKit Agents SDK with the VoicePipelineAgent, which provides:

1. STT → Response → TTS Pipeline:
   - Speech-to-Text (Deepgram or compatible STT) converts user audio to text
   - LLM processes the transcript and generates a response
   - TTS (OpenAI or compatible) converts the response to audio
   - Audio is published back to the LiveKit room

2. No-Overlap / Interruption Handling (#A):
   - VoicePipelineAgent includes built-in VAD (Voice Activity Detection) via Silero VAD
   - When the agent detects the user speaking (VAD triggers), it immediately stops
     its own TTS playback via the agent's built-in interruption logic
   - The `allow_interruptions=True` flag (default) enables this behavior
   - State machine: IDLE → LISTENING → THINKING → SPEAKING → IDLE
     The agent transitions back to LISTENING on any detected user speech,
     cancelling ongoing TTS if in SPEAKING state

3. Silence Handling (#B):
   - A background asyncio task monitors `last_interaction_time`
   - The timer is reset whenever the AGENT finishes speaking (agent_speech_committed),
     i.e. after TTS audio streaming completes. This is the correct anchor point:
     we want to know if the user has been silent since we last addressed them.
   - If no agent speech has been followed by user input for SILENCE_THRESHOLD (20 seconds),
     the agent uses `agent.say()` to play a one-shot reminder prompt
   - A `reminder_sent` flag prevents repeated reminders until the next interaction
   - The task uses asyncio.sleep() polling (non-blocking), so no audio is
     continuously published or looped
"""

import asyncio
import logging
import time
from typing import Optional

from dotenv import load_dotenv
from livekit.agents import (
    AutoSubscribe,
    JobContext,
    WorkerOptions,
    cli,
    llm,
)
from livekit.agents.voice_assistant import VoiceAssistant
from livekit.plugins import deepgram, openai, silero

load_dotenv(.env.local)

logger = logging.getLogger("voice-agent")

# How long (seconds) of silence before we send a reminder
SILENCE_THRESHOLD = 20.0
REMINDER_MESSAGE = "I'm still here if you'd like to continue our conversation."


def create_agent() -> VoiceAssistant:
    """
    Build the VoiceAssistant with:
    - Silero VAD for voice activity detection (no-overlap / interruption support)
    - Deepgram STT for speech-to-text
    - OpenAI LLM for generating "You said: <text>" responses
    - OpenAI TTS for text-to-speech output
    """
    initial_ctx = llm.ChatContext().append(
        role="system",
        text=(
            "You are a simple voice echo agent. "
            "When the user says something, respond ONLY with: "
            'You said: "<what the user said>" '
            "Do not add anything else. Repeat their words exactly."
        ),
    )

    return VoiceAssistant(
        vad=silero.VAD.load(),          # VAD drives the no-overlap logic
        stt=deepgram.STT(),             # Speech-to-text
        llm=openai.LLM(),               # LLM for response generation
        tts=openai.TTS(),               # Text-to-speech
        chat_ctx=initial_ctx,
        # allow_interruptions=True is the default:
        # When VAD detects the user speaking while the agent is talking,
        # the current TTS playback is cancelled immediately and the agent
        # begins listening again — ensuring no overlap.
    )


async def silence_monitor(
    agent: VoiceAssistant,
    last_interaction_ref: dict,
    stop_event: asyncio.Event,
) -> None:
    """
    Background task that watches for prolonged silence AFTER the agent last spoke.

    How it works:
    - Polls every second (non-blocking via asyncio.sleep)
    - Checks elapsed time since `last_interaction_ref["time"]`, which is updated
      when the AGENT finishes speaking (agent_speech_committed event) — i.e. after
      TTS audio streaming completes. This is the correct anchor: we measure silence
      from the moment we last addressed the user, not from when they last spoke.
    - If the gap exceeds SILENCE_THRESHOLD and no reminder has been sent yet,
      calls agent.say() for a one-shot reminder
    - Sets `last_interaction_ref["reminder_sent"]` so we don't loop the reminder
    - Resets on agent_speech_committed so each new agent utterance restarts the clock
    """
    logger.info("Silence monitor started (threshold: %ds)", SILENCE_THRESHOLD)
    while not stop_event.is_set():
        await asyncio.sleep(1.0)
        elapsed = time.time() - last_interaction_ref["time"]
        if elapsed >= SILENCE_THRESHOLD and not last_interaction_ref["reminder_sent"]:
            logger.info("Silence threshold reached — sending reminder")
            last_interaction_ref["reminder_sent"] = True
            # agent.say() publishes audio once and does not loop
            await agent.say(REMINDER_MESSAGE, allow_interruptions=True)


async def entrypoint(ctx: JobContext) -> None:
    """Main entry point called by the LiveKit worker for each job."""
    logger.info("Connecting to room: %s", ctx.room.name)
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    agent = create_agent()

    # Shared mutable reference for the silence monitor.
    # Initialised to now; the real clock starts ticking after the agent's
    # opening greeting fires agent_speech_committed.
    last_interaction_ref = {
        "time": time.time(),
        "reminder_sent": False,
    }

    @agent.on("agent_speech_committed")
    def on_agent_speech_committed(msg: llm.ChatMessage) -> None:
        """
        Fired after the agent finishes streaming TTS audio to the room.
        This is the correct anchor for the silence timer — we want 20 seconds
        of user silence SINCE WE LAST SPOKE, not since the user last spoke.
        """
        logger.info("Agent finished speaking — resetting silence timer")
        last_interaction_ref["time"] = time.time()
        last_interaction_ref["reminder_sent"] = False

    @agent.on("user_speech_committed")
    def on_user_speech_committed(msg: llm.ChatMessage) -> None:
        """
        Fired after the user finishes speaking and STT finalises the transcript.
        We also reset here so that if the user speaks before the agent replies,
        the silence clock doesn't fire mid-conversation.

        No-overlap note: by the time this fires, VAD has already detected speech
        onset and interrupted any ongoing TTS (handled internally by VoiceAssistant).
        """
        logger.info("User said: %s", msg.content)
        last_interaction_ref["time"] = time.time()
        last_interaction_ref["reminder_sent"] = False

    # Start the agent in the room
    agent.start(ctx.room)

    # Greet the user
    await agent.say("Hello! I'm listening. Go ahead and speak.", allow_interruptions=True)

    # Start silence monitor as a background task
    stop_event = asyncio.Event()
    monitor_task = asyncio.ensure_future(
        silence_monitor(agent, last_interaction_ref, stop_event)
    )

    try:
        # Keep running until the job is done
        await ctx.wait_for_participant()  # waits until a participant joins
        # Then run indefinitely until disconnected
        await asyncio.sleep(float("inf"))
    except asyncio.CancelledError:
        pass
    finally:
        stop_event.set()
        monitor_task.cancel()
        logger.info("Agent shutting down")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))