import sounddevice as sd
import soundfile as sf
import streamlit as st
import speech_recognition as sr

def record_audio(duration=5, samplerate=44100):
    """Record audio from microphone"""
    try:
        st.write("🎤 Recording... Please speak into your microphone.")
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1)
        sd.wait()
        return recording, samplerate
    except Exception as e:
        st.error(f"Error recording audio: {e}")
        return None, None

def save_audio(recording, samplerate, filename="temp_recording.wav"):
    """Save recorded audio to file"""
    try:
        sf.write(filename, recording, samplerate)
        return filename
    except Exception as e:
        st.error(f"Error saving audio: {e}")
        return None

def process_audio(filename):
    """Process audio file and return transcribed text"""
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(filename) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio)
        return text
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None
