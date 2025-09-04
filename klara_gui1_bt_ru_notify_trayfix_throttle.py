# -*- coding: utf-8 -*-
"""
Klara (GPT API + ElevenLabs TTS + Vosk RU 0.22 + PyQt5)
"""

import sys
import threading
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import json
import os
import numpy as np
import subprocess
import psutil
import webbrowser
from datetime import datetime
import requests
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTextEdit, QLineEdit,
    QVBoxLayout, QWidget, QSystemTrayIcon, QMenu,
    QAction, QLabel, QHBoxLayout
)
from PyQt5.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, pyqtSignal
from PyQt5.QtGui import QColor, QPalette, QIcon, QMovie
import soundfile as sf
import re
import time
import urllib.request
import zipfile
import shutil
import tempfile

# ===================== НАСТРОЙКИ / ПУТИ =====================

# Папка с моделью Vosk (полная модель, не small):
VOSK_MODEL_PATH = r"C:\Users\kaze\Desktop\klara\vosk-model"

TRIGGER_WORD = "клара"
ICON_PATH = os.path.join(os.path.dirname(__file__), "name1.ico")
START_SOUND_PATH = os.path.join(os.path.dirname(__file__), "start.mp3")
STOP_SOUND_PATH  = os.path.join(os.path.dirname(__file__), "stop.mp3")
WHY_SOUND_PATH   = os.path.join(os.path.dirname(__file__), "why.mp3")
END_SOUND_PATH   = os.path.join(os.path.dirname(__file__), "end.mp3")

# ---- OpenAI GPT API (через Chat Completions) ----
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "PUT_YOUR_OPENAI_KEY_HERE")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TIMEOUT = 25

# ---- ElevenLabs TTS ----
ELEVEN_API_KEY   = os.environ.get("ELEVEN_API_KEY", "PUT_YOUR_ELEVEN_KEY_HERE")
ELEVEN_VOICE_ID  = "QSM8BzHrVEW9vi9xYs4U"  # твой голос из Voice Library
ELEVEN_MODEL_ID  = os.environ.get("ELEVEN_MODEL_ID", "eleven_flash_v2")  # быстрый
ELEVEN_STABILITY = 0.4
ELEVEN_SIMILARITY= 0.85
ELEVEN_STYLE     = 0.25
ELEVEN_SPEECHRATE= 1.10  # чуть быстрее

# Фильтр мата в ответах (если True — будет заменять маты на х***)
ENABLE_SWEAR_FILTER = True

# ===================== ГЛОБАЛЬНЫЕ СОСТОЯНИЯ =====================

audio_queue = queue.Queue()
is_processing = threading.Event()
is_listening  = threading.Event()
tts_playing   = threading.Event()

current_speaker_name = "eleven"  # пока у нас один движок (ElevenLabs)

# HTTP-сессии
SESSION_OPENAI = requests.Session()
if OPENAI_API_KEY:
    SESSION_OPENAI.headers.update({
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    })

SESSION_ELEVEN = requests.Session()
if ELEVEN_API_KEY:
    SESSION_ELEVEN.headers.update({"xi-api-key": ELEVEN_API_KEY})

# ===================== АНГЛО-РУС ОЗВУЧКА ТЕРМИНОВ =====================

EN_TERM_PRON = {
    "wifi":"вай-фай","wi-fi":"вай-фай","bluetooth":"блютуз","steam":"стим",
    "spotify":"спотифай","discord":"дискорд","youtube":"ютуб","google":"гугл",
    "store":"стор","powershell":"пауэршелл","cmd":"си-эм-ди","gpt":"джи-пи-ти",
    "chatgpt":"чат джи-пи-ти","explorer":"эксплорер","task manager":"таск менеджер","taskmgr":"таскмгр"
}
def annotate_english_terms(text: str) -> str:
    if not text:
        return text
    out = text
    for eng, ru in EN_TERM_PRON.items():
        pattern = r'(?i)(?<![\w-])(' + re.escape(eng) + r')(?![\w-])'
        out = re.sub(pattern, lambda m: f"{m.group(1)} ({ru})", out)
    return out

# ===================== САНИТАЙЗЕР =====================

_BAD = re.compile(r"\b(хер|бля|блять|блядь|сука|нах|пизд)\S*", re.IGNORECASE)
def sanitize(text: str) -> str:
    if not ENABLE_SWEAR_FILTER:
        return text
    return _BAD.sub(lambda m: m.group(0)[0] + "***", text or "")

# ===================== UI: ВСПЛЫВАЮЩИЕ УВЕДОМЛЕНИЯ =====================

notification_windows = []
MAX_NOTIFICATIONS = 2

class NotificationWindow(QWidget):
    def __init__(self, message: str, is_processing: bool=False, timeout_ms: int=5000, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(320, 110)

        screen = QApplication.primaryScreen().geometry()
        self.move(screen.width() - self.width() - 16, screen.height() - self.height() - 16)

        outer = QVBoxLayout(self); outer.setContentsMargins(0,0,0,0)
        card = QWidget(self)
        card.setStyleSheet("""
            background-color:#4B0082;
            border:2px solid #8A2BE2;
            border-radius:16px;
        """)
        outer.addWidget(card)

        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12); layout.setSpacing(10)

        if is_processing:
            icon = QLabel(self)
            gif_path = os.path.join(os.path.dirname(__file__), "processing.gif")
            if os.path.exists(gif_path):
                mov = QMovie(gif_path); icon.setMovie(mov); mov.start()
            else:
                icon.setText("⏳")
            layout.addWidget(icon)
            text = QLabel("Обрабатываю команду... ⚡", self)
            text.setStyleSheet("color:white; font-size:12px;"); text.setWordWrap(True)
            layout.addWidget(text, 1)
        else:
            text = QLabel(str(message), self)
            text.setStyleSheet("color:white; font-size:12px;"); text.setWordWrap(True)
            layout.addWidget(text, 1)

        # анимация появления
        try:
            self.setWindowOpacity(0.0)
            anim = QPropertyAnimation(self, b"windowOpacity", self)
            anim.setDuration(180); anim.setStartValue(0.0); anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.InOutQuad); anim.start()
            self._anim = anim
        except Exception:
            pass

        self._timer = QTimer(self); self._timer.timeout.connect(self.close_notification)
        self._timer.start(timeout_ms)

    def close_notification(self):
        try:
            anim = QPropertyAnimation(self, b"windowOpacity", self)
            anim.setDuration(180); anim.setStartValue(self.windowOpacity()); anim.setEndValue(0.0)
            anim.setEasingCurve(QEasingCurve.InOutQuad)
            anim.finished.connect(self._final_close); anim.start()
            self._fade = anim
        except Exception:
            self._final_close()

    def _final_close(self):
        self.close()
        if self in notification_windows:
            notification_windows.remove(self)

def _prune_notifications():
    while len(notification_windows) > MAX_NOTIFICATIONS:
        try:
            w = notification_windows.pop(0); w.close()
        except Exception:
            pass

def show_notification(message: str, is_processing: bool=False, timeout_ms: int=5000):
    app = QApplication.instance()
    if app is None:
        class _Dummy: 
            def close(self): pass
        return _Dummy()
    win = NotificationWindow(message, is_processing=is_processing, timeout_ms=timeout_ms)
    notification_windows.append(win); _prune_notifications(); win.show()
    try: win.raise_()
    except Exception: pass
    return win

# ===================== СИСТЕМНЫЕ ЗВУКИ =====================

def _play_wav_bytes(wav_bytes: bytes):
    import io
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype='float32')
    sd.play(data, sr); sd.wait()

def play_sound(sound_path, volume=0.6):
    try:
        if os.path.exists(sound_path):
            audio_data, sample_rate = sf.read(sound_path, dtype='float32')
            audio_data = audio_data * float(volume)
            sd.play(audio_data, sample_rate); sd.wait()
            return True
    except Exception:
        pass
    return False

def play_activation_sound():
    if not play_sound(START_SOUND_PATH, 0.45):
        try:
            fs=44100; dur=0.22
            t=np.linspace(0,dur,int(fs*dur))
            sig=0.15*np.sin(2*np.pi*900*t)*np.exp(-4*t)
            sd.play(sig,fs); sd.wait()
        except Exception:
            pass

def play_stop_sound(): play_sound(STOP_SOUND_PATH, 0.45)
def play_why_sound():  play_sound(WHY_SOUND_PATH, 0.45)
def play_end_sound():  play_sound(END_SOUND_PATH, 0.45)

# ===================== VOSK: ЗАГРУЗКА ПОЛНОЙ RU МОДЕЛИ =====================

def download_vosk_model():
    chk = os.path.join(VOSK_MODEL_PATH, "conf", "mfcc.conf")
    if os.path.exists(chk):
        print("✅ Модель VOSK уже установлена"); return True
    url = "https://alphacephei.com/vosk/models/vosk-model-ru-0.22.zip"
    zip_path = os.path.join(os.path.dirname(__file__), "vosk-model-temp.zip")
    try:
        print("📥 Скачиваю модель VOSK...")
        urllib.request.urlretrieve(url, zip_path)
        print("📦 Распаковываю модель...")
        os.makedirs(VOSK_MODEL_PATH, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as z: z.extractall(os.path.dirname(__file__))
        extracted = os.path.join(os.path.dirname(__file__), "vosk-model-ru-0.22")
        if os.path.exists(extracted):
            for item in os.listdir(extracted):
                src = os.path.join(extracted, item)
                dst = os.path.join(VOSK_MODEL_PATH, item)
                if os.path.isdir(src): shutil.copytree(src, dst, dirs_exist_ok=True)
                else: shutil.copy2(src, dst)
            shutil.rmtree(extracted)
        os.remove(zip_path)
        print("✅ Модель VOSK успешно установлена!")
        return True
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return False

def setup_environment():
    os.makedirs(VOSK_MODEL_PATH, exist_ok=True)
    need = [
        os.path.join(VOSK_MODEL_PATH, "conf","mfcc.conf"),
        os.path.join(VOSK_MODEL_PATH, "am-final.mdl"),
    ]
    for f in need:
        if not os.path.exists(f):
            print("❌ Модель VOSK не найдена, скачиваю...")
            return download_vosk_model()
    print("✅ Модель VOSK готова к работе!")
    return True

# ===================== GPT: ВЫЗОВ ЧЕРЕЗ CHAT COMPLETIONS =====================

SYSTEM_PROMPT = (
    "Ты — Клара, добрый голосовой ассистент. Отвечай кратко, по делу и вежливо на русском. "
    "Если спрашивают определение/пояснение — дай 1–3 простых предложения. "
    "Не выдумывай фактов. Можно использовать эмодзи, но не перебарщивай."
)

def gpt_answer(user_text: str) -> str:
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("PUT_"):
        return "Нужен ключ OPENAI_API_KEY. Добавь его в переменные окружения. 🔑"

    url = f"{OPENAI_BASE_URL}/chat/completions"
    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0.5,
        "max_tokens": 180,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_text},
        ],
    }
    try:
        r = SESSION_OPENAI.post(url, json=payload, timeout=OPENAI_TIMEOUT)
        if not r.ok:
            return f"Ошибка GPT API: {r.status_code} {r.text[:180]}"
        data = r.json()
        text = (data["choices"][0]["message"]["content"] or "").strip()
        if not text:
            return "Не могу понять вопрос 🤔"
        # слегка украшать эмодзи при полном отсутствии
        if not any(c in text for c in ['😊','😄','😎','🤔','👍','❤️','⚡','🎯']):
            text += " 😊"
        return text
    except requests.Timeout:
        return "GPT долго не отвечает, попробуй снова чуть позже ⏳"
    except Exception as e:
        return f"Ошибка GPT: {e}"

# ===================== ElevenLabs: TTS =====================

_SENT_SPLIT = re.compile(r'(?<=[.!?…])\s+')

def split_sentences(text: str):
    text = (text or "").strip()
    if not text:
        return []
    parts = []
    for chunk in _SENT_SPLIT.split(text):
        c = chunk.strip()
        if not c:
            continue
        # рубим на короткие куски для минимальной задержки
        while len(c) > 260:
            cut = c[:260]
            sp = cut.rfind(' ')
            if sp > 200:
                parts.append(c[:sp])
                c = c[sp+1:]
            else:
                parts.append(cut)
                c = c[260:]
        parts.append(c)
    return parts

def speak_text(text: str):
    """Озвучка через ElevenLabs Flash (WAV одним ответом на фразу)."""
    txt = (text or "").strip()
    if not txt or not ELEVEN_API_KEY or ELEVEN_API_KEY.startswith("PUT_"):
        return
    try:
        sentences = split_sentences(txt)
        if not sentences:
            return
        for s in sentences:
            payload = {
                "text": s,
                "model_id": ELEVEN_MODEL_ID,
                "voice_settings": {
                    "stability": ELEVEN_STABILITY,
                    "similarity_boost": ELEVEN_SIMILARITY,
                    "style": ELEVEN_STYLE,
                    "use_speaker_boost": True,
                },
                "optimize_streaming_latency": 2,
                "output_format": "wav",
                "voice_speed": ELEVEN_SPEECHRATE,
            }
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
            tts_playing.set()
            try:
                r = SESSION_ELEVEN.post(url, json=payload, timeout=30)
                r.raise_for_status()
                _play_wav_bytes(r.content)
            finally:
                tts_playing.clear()
        print("✅ Голос воспроизведен (ElevenLabs)")
    except Exception as e:
        print(f"TTS error (ElevenLabs): {e}")

# ===================== КОМАНДЫ СИСТЕМЫ =====================

def _open_paint():     subprocess.Popen("mspaint.exe", shell=True);  return "Открываю Paint 🎨"
def _open_notepad():   subprocess.Popen("notepad.exe", shell=True);  return "Открываю Блокнот 📝"
def _open_calc():      subprocess.Popen("calc.exe", shell=True);     return "Открываю Калькулятор ➕"
def _open_cmd():       subprocess.Popen("cmd.exe", shell=True);      return "Открываю Командную строку ⌨️"
def _open_ps():        subprocess.Popen("powershell.exe", shell=True); return "Открываю PowerShell 💻"
def _open_youtube():   webbrowser.open("https://youtube.com");       return "Открываю YouTube 📺"
def _open_browser():   webbrowser.open("https://google.com");        return "Открываю Браузер 🌐"
def _open_settings():  subprocess.Popen("ms-settings:", shell=True);  return "Открываю Параметры Windows ⚙️"
def _open_store():     subprocess.Popen("ms-windows-store:", shell=True); return "Открываю Microsoft Store 🛒"
def _open_clock():     subprocess.Popen("ms-clock:", shell=True);     return "Открываю Часы ⏰"
def _time_now():       return f"Сейчас {datetime.now().strftime('%H:%M:%S')} ⏰"
def _date_today():     return f"Сегодня {datetime.now().strftime('%d.%m.%Y')} 📅"
def _mem_usage():      return f"Память: {psutil.virtual_memory().percent}% использовано 💾"
def _cpu_usage():      return f"Процессор: {psutil.cpu_percent()}% загрузки ⚡"

def _open_google_search(q: str):
    q=(q or "").strip()
    if q:
        webbrowser.open(f"https://www.google.com/search?q={q}")
        return f"Ищу в Google: {q} 🔍"
    return "Что искать? 🤔"

COMMANDS = [
    (("открой paint","краска","paint","mspaint"), _open_paint),
    (("блокнот","notepad"), _open_notepad),
    (("калькулятор",), _open_calc),
    (("cmd","консоль","терминал"), _open_cmd),
    (("powershell","пауэр шелл","пауэршелл"), _open_ps),
    (("youtube","ютуб"), _open_youtube),
    (("браузер","интернет"), _open_browser),
    (("параметры","настройки"), _open_settings),
    (("store","магазин"), _open_store),
    (("открой часы",), _open_clock),
    (("время","сколько времени","час"), _time_now),
    (("какая дата","дата","сегодня какое число"), _date_today),
    (("память","ram","оперативка"), _mem_usage),
    (("процессор","cpu"), _cpu_usage),
]

def execute_system_command(raw_cmd: str):
    cmd = (raw_cmd or "").lower().strip()
    if not cmd:
        return None
    if any(w in cmd for w in ("отбой","отключись","выключись")):
        return "exit_program"

    if "найди" in cmd and ("в интернете" in cmd or "гугл" in cmd):
        q = cmd.replace("найди","").replace("в интернете","").replace("гугл","").strip()
        return _open_google_search(q)
    if cmd.startswith("гугл "):
        return _open_google_search(cmd[5:].strip())

    for triggers, handler in COMMANDS:
        if any(t in cmd for t in triggers):
            try:
                return handler()
            except Exception as e:
                return f"Ошибка: {e} ❌"

    return None  # передадим в GPT

# ===================== LLM-ОТВЕТ (GPT) =====================

def get_ai_answer(user_text: str) -> str:
    ans = gpt_answer(user_text)
    if not ans:
        ans = "Не могу понять вопрос 🤔"
    # легкая обработка
    ans = annotate_english_terms(ans)
    ans = sanitize(ans)
    return ans

# ===================== ГЛАВНОЕ ОКНО =====================

class MainWindow(QMainWindow):
    append_text = pyqtSignal(str)

    def __init__(self, model_ready: bool):
        super().__init__()
        self.setWindowTitle("Клара - Ваш ассистент 😊")
        self.setGeometry(100, 100, 700, 600)
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        self._init_theme()

        layout = QVBoxLayout(); layout.setSpacing(15); layout.setContentsMargins(20,20,20,20)
        self.log = QTextEdit(); self.log.setPlaceholderText("Здесь будут ваши диалоги с Кларой..."); self.log.setReadOnly(True)
        self.input = QLineEdit(); self.input.setPlaceholderText("Напишите вопрос или скажите 'Клара'...")
        layout.addWidget(self.log); layout.addWidget(self.input)
        container = QWidget(); container.setLayout(layout); self.setCentralWidget(container)

        self.append_text.connect(self._log_message)
        self.input.returnPressed.connect(self._send_text_command)

        self._setup_tray()

        self._log_message("Клара запущена! 😊")
        if model_ready:
            self._log_message("Скажите 'Клара' для активации голосового режима 🎤")
        else:
            self._log_message("Голосовой режим недоступен. Текстовый режим 📝")

    def _init_theme(self):
        app = QApplication.instance()
        if not app: return
        app.setStyle("Fusion")
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(45, 0, 75))
        pal.setColor(QPalette.WindowText, QColor(255,255,255))
        pal.setColor(QPalette.Base, QColor(60,0,100))
        pal.setColor(QPalette.AlternateBase, QColor(45,0,75))
        pal.setColor(QPalette.ToolTipBase, QColor(255,255,255))
        pal.setColor(QPalette.ToolTipText, QColor(255,255,255))
        pal.setColor(QPalette.Text, QColor(255,255,255))
        pal.setColor(QPalette.Button, QColor(80,0,130))
        pal.setColor(QPalette.ButtonText, QColor(255,255,255))
        pal.setColor(QPalette.BrightText, QColor(255,0,0))
        pal.setColor(QPalette.Link, QColor(170,85,255))
        pal.setColor(QPalette.Highlight, QColor(120,0,200))
        pal.setColor(QPalette.HighlightedText, QColor(255,255,255))
        app.setPalette(pal)
        app.setStyleSheet("""
            QTextEdit { background-color:#3C0064; color:white; border:2px solid #6A0DAD;
                        border-radius:10px; padding:10px; font-size:12px; }
            QLineEdit { background-color:#3C0064; color:white; border:2px solid #6A0DAD;
                        border-radius:15px; padding:10px; font-size:14px; selection-background-color:#8A2BE2; }
            QLineEdit:focus { border:2px solid #9370DB; }
        """)

    def _setup_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray_icon = QSystemTrayIcon(self)
        if os.path.exists(ICON_PATH):
            self.tray_icon.setIcon(QIcon(ICON_PATH))
        tray = QMenu()
        a_show = QAction("Показать", self); a_show.triggered.connect(self.show); tray.addAction(a_show)
        a_hide = QAction("Свернуть в трей", self); a_hide.triggered.connect(self.hide); tray.addAction(a_hide)
        a_exit = QAction("Выход", self); a_exit.triggered.connect(self._quit_app); tray.addAction(a_exit)
        self.tray_icon.setContextMenu(tray)
        self.tray_icon.activated.connect(lambda r: self.show() if r==QSystemTrayIcon.DoubleClick else None)
        self.tray_icon.show()

    def _quit_app(self):
        play_end_sound()
        QTimer.singleShot(120, QApplication.quit)

    def closeEvent(self, ev):
        ev.ignore(); self.hide()
        if hasattr(self, "tray_icon"):
            self.tray_icon.showMessage("Клара 😊", "Ассистент свернут в трей. Для выхода — меню в трее.",
                                       QSystemTrayIcon.Information, 2000)

    def _log_message(self, message: str):
        self.log.append(message); self.log.ensureCursorVisible()

    def _send_text_command(self):
        text = self.input.text().strip()
        if text and not is_processing.is_set():
            self.input.clear()
            self.append_text.emit(f"Вы: {text}")
            threading.Thread(target=self._process_command_thread, args=(text,), daemon=True).start()

    def _process_command_thread(self, command: str):
        is_processing.set()
        processing_notification = None
        if not self.isVisible():
            processing_notification = show_notification("Обрабатываю команду... ⚡", is_processing=True)

        try:
            sys_res = execute_system_command(command)
            if sys_res:
                if sys_res == "exit_program":
                    QTimer.singleShot(0, self._quit_app); return
                answer = sys_res
            else:
                answer = get_ai_answer(command)

            self.append_text.emit(f"Клара: {answer}")
            if not self.isVisible():
                show_notification(f"Клара: {answer}")
            speak_text(answer)

        except Exception as e:
            err = f"Ошибка: {e} ❌"
            self.append_text.emit(err)
            if not self.isVisible(): show_notification(err)
        finally:
            is_processing.clear()
            if processing_notification: processing_notification.close()

# ===================== АУДИО / РАСПОЗНАВАНИЕ =====================

def audio_callback(indata, frames, time_info, status):
    """Во время обработки команды или проигрывания TTS — микрофон не пишем,
       а во время is_listening — пишем (чтобы ловить команду)"""
    try:
        if is_processing.is_set() or tts_playing.is_set():
            return
        audio_queue.put(bytes(indata))
    except Exception:
        pass

def process_audio_loop(window: MainWindow, model: Model):
    if model is None:
        print("Модель VOSK не готова"); return
    main_recognizer = KaldiRecognizer(model, 16000)
    silence_counter = 0

    while True:
        try:
            data = audio_queue.get(timeout=1)
            if main_recognizer.AcceptWaveform(data):
                result = json.loads(main_recognizer.Result())
                text = (result.get('text') or "").lower().strip()
                if text:
                    print(f"Услышала: {text}")
                    silence_counter = 0

                    # Активация
                    if TRIGGER_WORD in text and not is_processing.is_set() and not is_listening.is_set():
                        print("Активация"); play_activation_sound(); is_listening.set()
                        if not window.isVisible(): show_notification("Слушаю? Говори. 🎤")
                        window.append_text.emit("Слушаю? Говори. 🎤")

                        cmd_rec = KaldiRecognizer(model, 16000)
                        command_text = ""; start = time.time(); silent = 0

                        while time.time() - start < 5 and not is_processing.is_set():
                            try:
                                d = audio_queue.get(timeout=0.1)
                                if cmd_rec.AcceptWaveform(d):
                                    r = json.loads(cmd_rec.Result())
                                    part = (r.get('text') or "").strip()
                                    if part:
                                        command_text += " " + part
                                        print(f"Команда: {part}"); silent = 0
                                    else:
                                        silent += 1
                                        if silent > 3: play_why_sound(); silent = 0
                                else:
                                    silent += 1
                                    if silent > 3: play_why_sound(); silent = 0
                            except queue.Empty:
                                silent += 1
                                if silent > 3: play_why_sound(); silent = 0
                                continue

                        is_listening.clear()
                        final = command_text.strip()
                        if final:
                            if not window.isVisible(): show_notification(f"Вы: {final}")
                            window.append_text.emit(f"Вы: {final}")
                            play_stop_sound()
                            threading.Thread(target=window._process_command_thread, args=(final,), daemon=True).start()
                        else:
                            if not window.isVisible(): show_notification("Не расслышала 🤔")
                            window.append_text.emit("Не расслышала 🤔"); play_why_sound()

            else:
                silence_counter += 1
                if silence_counter > 10: silence_counter = 0
        except queue.Empty:
            silence_counter += 1
            if silence_counter > 10: silence_counter = 0
            continue
        except Exception as e:
            print(f"Ошибка обработки аудио: {e}")
            is_processing.clear(); is_listening.clear()

# ===================== MAIN =====================

def main():
    model_ready = setup_environment()
    model = None
    if model_ready:
        try:
            model = Model(VOSK_MODEL_PATH); print("Модель Vosk загружена!")
        except Exception as e:
            print(f"Ошибка загрузки Vosk: {e}"); model_ready = False

    app = QApplication(sys.argv)
    window = MainWindow(model_ready=model_ready)

    if model_ready and model:
        try:
            input_device = sd.default.device[0]
            devices = sd.query_devices()
            mic_name = devices[input_device]['name']
            print(f"Микрофон: {mic_name}")
            window.append_text.emit(f"Микрофон: {mic_name}")
            window.append_text.emit("Голосовой режим активирован 🎤")

            stream = sd.RawInputStream(
                samplerate=16000, blocksize=8000, device=input_device,
                dtype='int16', channels=1, callback=audio_callback
            )
            audio_thread = threading.Thread(target=process_audio_loop, args=(window, model), daemon=True)
            audio_thread.start()

            with stream:
                window.show(); sys.exit(app.exec_())

        except Exception as e:
            window.append_text.emit(f"Ошибка микрофона: {e}")
            window.append_text.emit("Проверьте подключение микрофона 🔌")
            window.append_text.emit("Работаю в текстовом режиме 📝")
            window.show(); sys.exit(app.exec_())
    else:
        window.append_text.emit("Работаю в текстовом режиме 📝")
        window.show(); sys.exit(app.exec_())

if __name__ == "__main__":
    main()
