import io
import os
import re
import subprocess
import tempfile

# --- 1. Speech-to-Text (Gemini Audio + SpeechRecognition Fallback) ---
def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """Transcribe recorded voice audio bytes into text using Gemini or SpeechRecognition."""
    if not audio_bytes:
        raise ValueError("No audio data recorded.")
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    "Transcribe the spoken audio accurately into plain text. Return ONLY the spoken words. "
                    "If there is no speech, return an empty string.",
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
            )
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception:
            pass
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data).strip()
        if text:
            return text
    except ImportError as exc:
        if not api_key:
            raise ValueError("Add GOOGLE_API_KEY or install SpeechRecognition to transcribe voice.") from exc
    except Exception as exc:
        raise ValueError(f"Could not understand audio: {exc}") from exc
    raise ValueError("No speech detected in recording. Please speak clearly and try again.")

# --- 2. Voice Command Intent Parser ---
def parse_voice_command(transcript: str) -> tuple[str, str]:
    """Map spoken transcript into an app action or normal prompt: (action, payload)."""
    text = " ".join((transcript or "").split()).strip()
    text = re.sub(r"^(hey|ok|hi)\s+(assistant|chatbot|gemini)[,:\s]+", "", text, flags=re.I).strip()
    norm = re.sub(r"[^\w\s]", "", text).lower().strip()
    if norm in {"new chat", "start new chat", "start a new chat", "create new chat", "clear chat", "reset chat"}:
        return ("new_chat", "")
    if norm in {"turn on voice", "enable voice", "enable voice reply", "speak replies", "unmute voice"}:
        return ("voice_on", "")
    if norm in {"turn off voice", "disable voice", "disable voice reply", "mute voice", "stop speaking"}:
        return ("voice_off", "")
    if norm in {"list chats", "show chats", "show chat history", "show conversations", "list conversations"}:
        return ("list_chats", "")
    if norm in {"summarize pdf", "summarize the pdf", "summarize my pdf", "summarize document", "summarize this document"}:
        return ("summarize_pdf", "Summarize the key points from the uploaded PDF.")
    return ("prompt", text)

# --- 3. Text-to-Speech (Clean Text -> WAV Bytes) ---
def _clean_for_speech(text: str, max_chars: int = 600) -> str:
    """Strip markdown and URLs so spoken output sounds natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", text or "")
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[#*_`>|~]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = cleaned[:max_chars].rsplit(" ", 1)[0]
    return (cutoff if len(cutoff) >= 100 else cleaned[:max_chars]) + "."

def synthesize_speech(text: str) -> bytes | None:
    """Convert assistant text into WAV audio bytes using pyttsx3 or Windows System.Speech."""
    spoken = _clean_for_speech(text)
    if not spoken:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name
        try:
            import pyttsx3
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.save_to_file(spoken, tmp_path)
            engine.runAndWait()
            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 44:
                with open(tmp_path, "rb") as f:
                    return f.read()
        except Exception:
            pass
        if os.name == "nt":
            env = os.environ.copy()
            env["TTS_TEXT"] = spoken
            env["TTS_OUT"] = tmp_path
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SetOutputToWaveFile($env:TTS_OUT); "
                "$s.Speak($env:TTS_TEXT); "
                "$s.Dispose()"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env, capture_output=True, timeout=20, check=False)
            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 44:
                with open(tmp_path, "rb") as f:
                    return f.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return None
