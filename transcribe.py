#!/usr/bin/env python3
"""
always-on: live mic transcription + pun engine.
v1 — continuous transcription with local LLM pun generation via ollama.
"""

import sys
import json
import time
import queue
import threading
from urllib.request import urlopen, Request

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# --- Config ---
MODEL_SIZE = "medium"           # better transcription quality
SAMPLE_RATE = 16000             # whisper expects 16kHz
CHUNK_DURATION = 2              # seconds per chunk (down from 3 for speed)
SILENCE_THRESHOLD = 0.01        # RMS below this = silence
DEVICE = None                   # None = default mic

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.1:8b"
PUN_INTERVAL = 15               # minimum seconds between pun attempts
WITTINESS_THRESHOLD = 6         # 1-10; only print puns scoring >= this
TRANSCRIPT_WINDOW = 60          # seconds of transcript to feed the pun engine

PUN_SYSTEM_PROMPT = """\
You are a sharp-witted comedian eavesdropping on a live conversation. \
Your job: craft a single pun or piece of wordplay based on what's being said.

Rules:
- The pun MUST relate to the actual conversation content
- Prioritize clever double meanings over groan-worthy obvious puns
- One pun only, keep it to 1-2 sentences max
- After writing the pun, rate its wittiness from 1-10 (10 = genuinely hilarious)
- Be honest with the rating — most puns are 4-6. A 7+ should make someone actually laugh.

Respond ONLY with valid JSON, no markdown fencing:
{"pun": "your pun here", "rating": 7, "reasoning": "why it works"}
"""

# --- Globals ---
audio_queue: queue.Queue[np.ndarray] = queue.Queue()
transcript_lock = threading.Lock()
transcript_log: list[tuple[float, str]] = []  # (timestamp, text)


def audio_callback(indata: np.ndarray, frames: int, time_info, status):
    if status:
        print(f"\n[audio: {status}]", file=sys.stderr)
    audio_queue.put(indata.copy())


def is_silent(audio: np.ndarray) -> bool:
    return np.sqrt(np.mean(audio ** 2)) < SILENCE_THRESHOLD


def transcription_loop(model: WhisperModel):
    """Transcribe mic audio, print to terminal, feed transcript buffer."""
    buffer = np.array([], dtype=np.float32)
    target_samples = int(SAMPLE_RATE * CHUNK_DURATION)

    while True:
        chunk = audio_queue.get()
        buffer = np.concatenate([buffer, chunk.flatten()])

        if len(buffer) < target_samples:
            continue

        audio_segment = buffer[:target_samples]
        buffer = buffer[target_samples:]

        if is_silent(audio_segment):
            continue

        segments, _ = model.transcribe(
            audio_segment,
            beam_size=3,       # down from 5 for speed
            language="en",
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=300,
            ),
        )

        for seg in segments:
            text = seg.text.strip()
            if text:
                now = time.time()
                print(f"  {text}", flush=True)
                with transcript_lock:
                    transcript_log.append((now, text))


def get_recent_transcript() -> str:
    """Return transcript text from the last TRANSCRIPT_WINDOW seconds."""
    cutoff = time.time() - TRANSCRIPT_WINDOW
    with transcript_lock:
        recent = [text for ts, text in transcript_log if ts >= cutoff]
    return " ".join(recent)


def call_ollama(prompt: str) -> str | None:
    """Hit the local ollama REST API. Returns response text or None on failure."""
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": PUN_SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.9,
            "num_predict": 200,
        },
    }).encode()

    req = Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data.get("response", "")
    except Exception as e:
        print(f"\n[ollama error: {e}]", file=sys.stderr)
        return None


def parse_pun_response(raw: str) -> tuple[str, int] | None:
    """Extract pun and rating from LLM JSON response. Returns (pun, rating) or None."""
    # Try to find JSON in the response (LLMs sometimes add prose around it)
    raw = raw.strip()
    # Strip markdown fencing if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        return None
    try:
        obj = json.loads(raw[start:end])
        pun = obj.get("pun", "").strip()
        rating = int(obj.get("rating", 0))
        if pun and rating:
            return pun, rating
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    return None


def pun_engine_loop():
    """Background loop: periodically generate puns from recent transcript."""
    last_attempt = 0.0

    while True:
        time.sleep(2)  # poll interval

        now = time.time()
        if now - last_attempt < PUN_INTERVAL:
            continue

        transcript = get_recent_transcript()
        if len(transcript.split()) < 8:
            continue  # not enough material

        last_attempt = now

        prompt = (
            f"Here is the recent conversation you're listening to:\n\n"
            f"\"{transcript}\"\n\n"
            f"Generate a pun based on this conversation."
        )

        raw = call_ollama(prompt)
        if not raw:
            continue

        result = parse_pun_response(raw)
        if not result:
            continue

        pun, rating = result
        if rating >= WITTINESS_THRESHOLD:
            print(f"\n  🎭 [{rating}/10] {pun}\n", flush=True)


def main():
    print(f"Loading whisper model '{MODEL_SIZE}'...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
    print("Model loaded.")

    print(f"\nAudio devices:")
    print(sd.query_devices())
    print()

    device_info = sd.query_devices(DEVICE, "input")
    print(f"Using: {device_info['name']}")
    print(f"Pun engine: {OLLAMA_MODEL} (threshold: {WITTINESS_THRESHOLD}/10, interval: {PUN_INTERVAL}s)")
    print(f"Listening... (Ctrl+C to stop)\n")
    print("=" * 60)

    # Start worker threads
    threading.Thread(target=transcription_loop, args=(model,), daemon=True).start()
    threading.Thread(target=pun_engine_loop, daemon=True).start()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=int(SAMPLE_RATE * 0.5),
        device=DEVICE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            print("\n\nStopped.")


if __name__ == "__main__":
    main()
