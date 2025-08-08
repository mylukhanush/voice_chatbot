
import whisper
import pyttsx3
import google.generativeai as genai
import sounddevice as sd
import numpy as np
import tempfile
import scipy.io.wavfile as wavfile


# -------------------------------
# Step 1: Setup Gemini API
# -------------------------------
GOOGLE_API_KEY = "AIzaSyDDUxByPNBPrSocR4PtU8htTxxK7j97PQs"  # 🔐 Replace with your actual Gemini API key
genai.configure(api_key=GOOGLE_API_KEY)

model = genai.GenerativeModel("gemini-1.5-flash")
chat = model.start_chat()

# -------------------------------
# Step 2: Initialize Text-to-Speech (TTS)
# -------------------------------
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)  # Speech speed
voices = tts_engine.getProperty('voices')
if voices:
    tts_engine.setProperty('voice', voices[1].id)  # Try to use a female voice

def speak(text):
    """Speak the bot response aloud."""
    print("Bot:", text)
    tts_engine.say(text)
    tts_engine.runAndWait()

# -------------------------------
# Step 3: Load Whisper STT model
# -------------------------------
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")  # You can use 'small', 'medium', etc.

# -------------------------------
# Step 4: Record user voice and transcribe it
# -------------------------------
def listen():
    duration = 5  # in seconds
    fs = 16000  # Sample rate
    print("🎤 Listening... Speak now.")
    try:
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wavfile.write(f.name, fs, audio)
            result = whisper_model.transcribe(f.name)
            text = result["text"].strip()
            print("You:", text)
            return text
    except Exception as e:
        print("Error during listening/transcription:", e)
        return ""

# -------------------------------
# Step 5: Main Interaction Loop
# -------------------------------
print("🤖 Voice Chatbot is running. Say 'bye' to exit.")
speak("Hi! How can I help you today?")

while True:
    user_input = listen()
    if not user_input:
        continue

    if "bye" in user_input.lower():
        speak("Goodbye! Have a nice day.")
        break

    try:
        response = chat.send_message(user_input)
        bot_reply = response.text.strip()
        speak(bot_reply)
    except Exception as e:
        print("Gemini API error:", e)
        speak("Sorry, something went wrong while getting the response.")

