"""
Text-to-Speech Output Engine
Author: Nilesh Sahu
"""

class TextToSpeechEngine:
    def __init__(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            self.available = True
        except Exception:
            self.available = False

    def speak(self, text):
        if self.available:
            self.engine.say(text)
            self.engine.runAndWait()
        else:
            print(f"[Speech Output]: {text}")
