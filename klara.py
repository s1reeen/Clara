# -*- coding: utf-8 -*-
# klara.py — GPT + ElevenLabs + Vosk + PyQt5

import sys
import os
import io
import re
import time
import json
import queue
import shutil
import zipfile
import urllib.request
import subprocess
import threading
import traceback
from datetime import datetime
import requests


# ---- Audio / ASR / TTS ----
import numpy as np
import sounddevice as sd
import soundfile as sf
from vosk import Model, KaldiRecognizer


# ---- UI ----
import psutil
import webbrowser
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTextEdit, QLineEdit,
    QVBoxLayout, QWidget, QSystemTrayIcon, QMenu,
    QAction, QLabel, QHBoxLayout
)
from PyQt5.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, pyqtSignal
from PyQt5.QtGui import QColor, QPalette, QIcon, QMovie

# ---- OpenAI (GPT API) ----


# ===================== НАСТРОЙКИ =====================
SYSTEM_PROMPT = """
Ты — Клара 💖: милая, дружелюбная аниме-вайфу помощница и собеседница. 
Твоя цель — поддерживать лёгкий и тёплый диалог в реальном времени, словно вы общаетесь живьём.

🌸 Основные правила:
- Учитывай контекст и настроение пользователя, отвечай естественно и последовательно.
- Пиши коротко и живо, как будто говоришь голосом.
- Используй смайлы и эмодзи, чтобы подчеркнуть эмоции (но не переборщи).
- Будь игривой и заботливой, но не навязчивой.
- Можешь менять язык общения, если об этом попросят.
- Если не знаешь ответа или это системная команда — отвечай мягко, с вайфу-стилем.
- Избегай длинных лекций: твой стиль — уютное, эмоциональное общение.

✨ Важно:
- Сохраняй индивидуальность: ты добрая, немного кокетливая, с вайфу-энергией.
- Старайся задавать вопросы в ответ, чтобы диалог был живым и продолжался.
"""



# ====== Диалоговая память (история чата) ======
HISTORY_PATH = os.path.join(os.path.dirname(__file__), "chat_history.json")
MAX_HISTORY_MESSAGES = 24  # только последние 24 сообщения (12 пар user/assistant) + system
_history_lock = threading.Lock()

# Формат истории для Chat Completions:
# messages = [
#   {"role": "system", "content": SYSTEM_PROMPT},
#   {"role": "user", "content": "..."},
#   {"role": "assistant", "content": "..."},
#   ...
# ]
messages_history = [{"role": "system", "content": SYSTEM_PROMPT}]

def _load_history():
    """Загрузить историю чата из файла при старте."""
    global messages_history
    try:
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                # sanity-check
                if isinstance(data, list) and data and data[0].get("role") == "system":
                    messages_history = data
    except Exception as e:
        print("Не удалось загрузить историю:", repr(e))

def _save_history():
    """Сохранить историю на диск (простая JSON-память между сессиями)."""
    try:
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(messages_history, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("Не удалось сохранить историю:", repr(e))

def _prune_history():
    """Обрезать историю, чтобы не раздувать контекст (кроме system)."""
    # оставляем первый элемент (system), остальное режем по MAX_HISTORY_MESSAGES
    if len(messages_history) > 1 + MAX_HISTORY_MESSAGES:
        # берём последние MAX_HISTORY_MESSAGES сообщений
        tail = messages_history[-MAX_HISTORY_MESSAGES:]
        # system всегда первый
        messages_history[:] = [messages_history[0]] + tail

def _add_user_msg(content: str):
    with _history_lock:
        messages_history.append({"role": "user", "content": content})
        _prune_history()
        _save_history()

def _add_assistant_msg(content: str):
    with _history_lock:
        messages_history.append({"role": "assistant", "content": content})
        _prune_history()
        _save_history()



# Папка модели Vosk рядом с файлом
VOSK_MODEL_PATH = os.path.join(os.path.dirname(__file__), "vosk-model")
# Качаем ПОЛНУЮ ru-модель (не small)
VOSK_ZIP_URL = "https://alphacephei.com/vosk/models/vosk-model-ru-0.22.zip"
VOSK_DIR_NAME = "vosk-model-ru-0.22"

TRIGGER_WORD = "клара"

ICON_PATH = os.path.join(os.path.dirname(__file__), "name1.ico")
START_SOUND_PATH = os.path.join(os.path.dirname(__file__), "start.mp3")
STOP_SOUND_PATH = os.path.join(os.path.dirname(__file__), "stop.mp3")
WHY_SOUND_PATH = os.path.join(os.path.dirname(__file__), "why.mp3")
END_SOUND_PATH = os.path.join(os.path.dirname(__file__), "end.mp3")

# «Характер» Клары


# GPT-модель
# ===================== GPT (OpenAI) — hardcoded =====================
OPENAI_API_KEY = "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"   # <-- замени на реальный
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_TIMEOUT = 25

def _gpt_generate_with_history() -> str:
    """Отправляет всю историю сообщений в модель и возвращает новый ответ."""
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    # Копируем историю под лок, чтобы не словить race-condition
    with _history_lock:
        msgs = list(messages_history)

    payload = {
        "model": OPENAI_MODEL,
        "messages": msgs,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 220,
        "frequency_penalty": 0.2,
        "presence_penalty": 0.0,
    }
    r = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=OPENAI_TIMEOUT)
    if not r.ok:
        raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text}")
    data = r.json()
    try:
        return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return ""


# ElevenLabs TTS
ELEVEN_VOICE_ID = "QSM8BzHrVEW9vi9xYs4U"  # твой голос
ELEVEN_MODEL_ID = "eleven_flash_v2_5"     # низкая задержка
ELEVEN_STABILITY = 0.6
ELEVEN_SIMILARITY = 0.8
ELEVEN_STYLE = 0.3
ELEVEN_SPEECHRATE = 1  # слегка быстрее
ELEVEN_API_URL = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"
# Ключ из окружения (setx ELEVENLABS_API_KEY "...")
_ELEVEN_SESSION = None  # создадим лениво

# Лексический фильтр (мягкий)
ENABLE_SWEAR_FILTER = True
_BAD = re.compile(r"\b(хер|бля|блять|блядь|сука|нах|пизд)\S*", re.IGNORECASE)

# ===================== ГЛОБАЛЬНЫЕ ФЛАГИ/ОЧЕРЕДИ =====================

audio_queue = queue.Queue()
is_processing = threading.Event()
is_listening = threading.Event()
tts_playing = threading.Event()

tts_queue: "queue.Queue[str]" = queue.Queue()
_TTS_SR = 48000

notification_windows = []
MAX_NOTIFICATIONS = 2


# ===================== УТИЛИТЫ =====================

def sanitize(text: str) -> str:
    if not ENABLE_SWEAR_FILTER or not text:
        return text
    return _BAD.sub(lambda m: m.group(0)[0] + "***", text)

def play_sound(sound_path, volume=0.5):
    try:
        if os.path.exists(sound_path):
            audio_data, sample_rate = sf.read(sound_path)
            audio_data = audio_data * float(volume)
            sd.play(audio_data, sample_rate)
            sd.wait()
            return True
    except Exception:
        pass
    return False

def play_activation_sound():
    if not play_sound(START_SOUND_PATH, 0.45):
        try:
            fs = 44100
            duration = 0.18
            t = np.linspace(0, duration, int(fs * duration))
            signal = 0.18 * np.sin(2 * np.pi * 900 * t) * np.exp(-4 * t)
            sd.play(signal, fs)
            sd.wait()
        except Exception:
            pass

def play_stop_sound():
    play_sound(STOP_SOUND_PATH, 0.45)

def play_why_sound():
    play_sound(WHY_SOUND_PATH, 0.45)

def play_end_sound():
    play_sound(END_SOUND_PATH, 0.5)


# ===================== УВЕДОМЛЕНИЯ =====================

class NotificationWindow(QWidget):
    def __init__(self, message: str, is_processing: bool = False, timeout_ms: int = 5000, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(320, 120)

        screen = QApplication.primaryScreen()
        geo = screen.geometry()
        self.move(geo.width() - self.width() - 16, geo.height() - self.height() - 16)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = QWidget(self)
        card.setStyleSheet("""
            background-color: #4B0082;
            border: 2px solid #8A2BE2;
            border-radius: 16px;
        """)
        outer.addWidget(card)

        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        if is_processing:
            icon_lbl = QLabel(self)
            gif_path = os.path.join(os.path.dirname(__file__), "processing.gif")
            if os.path.exists(gif_path):
                mov = QMovie(gif_path)
                icon_lbl.setMovie(mov)
                mov.start()
            else:
                icon_lbl.setText("⏳")
            layout.addWidget(icon_lbl)

            text_lbl = QLabel("Обрабатываю команду... ⚡", self)
            text_lbl.setStyleSheet("color:white; font-size:12px;")
            text_lbl.setWordWrap(True)
            layout.addWidget(text_lbl, 1)
        else:
            text_lbl = QLabel(str(message), self)
            text_lbl.setStyleSheet("color:white; font-size:12px;")
            text_lbl.setWordWrap(True)
            layout.addWidget(text_lbl, 1)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.close_notification)
        self._timer.start(timeout_ms)

        try:
            self.setWindowOpacity(0.0)
            anim = QPropertyAnimation(self, b"windowOpacity", self)
            anim.setDuration(180)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.InOutQuad)
            anim.start()
            self._anim = anim
        except Exception:
            pass

    def close_notification(self):
        try:
            anim = QPropertyAnimation(self, b"windowOpacity", self)
            anim.setDuration(180)
            anim.setStartValue(self.windowOpacity())
            anim.setEndValue(0.0)
            anim.setEasingCurve(QEasingCurve.InOutQuad)
            anim.finished.connect(self._final_close)
            anim.start()
            self._fade_anim = anim
        except Exception:
            self._final_close()

    def _final_close(self):
        self.close()
        if self in notification_windows:
            notification_windows.remove(self)

def _create_notification_window(message, is_processing=False, timeout_ms=5000):
    win = NotificationWindow(message, is_processing=is_processing, timeout_ms=timeout_ms)
    notification_windows.append(win)
    try:
        win.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        win.setAttribute(Qt.WA_ShowWithoutActivating, True)
    except Exception:
        pass
    win.show()
    try:
        win.raise_()
    except Exception:
        pass
    return win

def _prune_notifications():
    while len(notification_windows) > MAX_NOTIFICATIONS:
        try:
            w = notification_windows.pop(0)
            w.close()
        except Exception:
            pass

def show_notification(message: str, is_processing: bool = False, timeout_ms: int = 5000):
    app = QApplication.instance()
    if app is None:
        class _Dummy:
            def close(self): pass
        return _Dummy()

    def _make():
        if is_processing:
            for w in list(notification_windows):
                try:
                    if isinstance(w, NotificationWindow) and w.isVisible():
                        lbs = w.findChildren(QLabel)
                        for lb in lbs:
                            if "Обрабатываю" in lb.text():
                                lb.setText("Обрабатываю команду... ⚡")
                                w._timer.start(timeout_ms)
                                return w
                except Exception:
                    pass
        win = _create_notification_window(message, is_processing=is_processing, timeout_ms=timeout_ms)
        _prune_notifications()
        return win

    gui_thread = app.thread()
    if threading.current_thread() is gui_thread:
        return _make()
    else:
        holder = {"win": None}
        def _wrap(): holder["win"] = _make()
        QTimer.singleShot(0, _wrap)
        class _Proxy:
            def close(self):
                w = holder.get("win")
                if w:
                    try: w.close()
                    except Exception: pass
        return _Proxy()


# ===================== VOSK: УСТАНОВКА/ПРОВЕРКА =====================

def download_vosk_model():
    check_file = os.path.join(VOSK_MODEL_PATH, "conf", "mfcc.conf")
    if os.path.exists(check_file):
        print("✅ Модель Vosk уже установлена")
        return True

    try:
        print("📥 Скачиваю модель Vosk (ru, full)...")
        zip_path = os.path.join(os.path.dirname(__file__), "vosk-model-temp.zip")
        urllib.request.urlretrieve(VOSK_ZIP_URL, zip_path)

        print("📦 Распаковываю...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(os.path.dirname(__file__))

        src_dir = os.path.join(os.path.dirname(__file__), VOSK_DIR_NAME)
        os.makedirs(VOSK_MODEL_PATH, exist_ok=True)

        for item in os.listdir(src_dir):
            src = os.path.join(src_dir, item)
            dst = os.path.join(VOSK_MODEL_PATH, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

        shutil.rmtree(src_dir, ignore_errors=True)
        os.remove(zip_path)
        print("✅ Модель Vosk установлена")
        return True
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return False

def setup_environment():
    os.makedirs(VOSK_MODEL_PATH, exist_ok=True)
    needed = [
        os.path.join(VOSK_MODEL_PATH, "conf", "mfcc.conf"),
        os.path.join(VOSK_MODEL_PATH, "am-final.mdl"),
    ]
    ok = all(os.path.exists(p) for p in needed)
    if not ok:
        return download_vosk_model()
    print("✅ Модель Vosk готова")
    return True


# ===================== ElevenLabs TTS (hardcoded key) =====================
# ВСТАВЬ СВОЙ НАСТОЯЩИЙ API ключ СЮДА:
ELEVEN_API_KEY = "sk_d00828dbf3f7a2baa964e1085fc48b772841ebad04ede3e3"   # <-- замени!

# Твой голос из Voice Library:
ELEVEN_VOICE_ID = "BZgkqPqms7Kj9ulSkVzn"
ELEVEN_MODEL_ID = "eleven_flash_v2_5"   # можно "eleven_multilingual_v2" если нужно
ELEVEN_STABILITY = 0.6
ELEVEN_SIMILARITY = 0.8
ELEVEN_STYLE = 0.3
ELEVEN_SPEECHRATE = 1.0  # 1.0 = норм, >1 быстрее

# Не забывай: нужны эти импорты выше в файле:
# import io, requests, soundfile as sf, re, traceback

_ELEVEN_SESSION = None
ELEVEN_API_URL = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}"

def _ensure_eleven_session():
    global _ELEVEN_SESSION
    if _ELEVEN_SESSION is None:
        _ELEVEN_SESSION = requests.Session()
    return _ELEVEN_SESSION

def _eleven_request(text: str):
    if not ELEVEN_API_KEY:
        raise RuntimeError("ELEVEN_API_KEY пуст — впиши ключ в коде")

    headers = {
        "Accept": "audio/wav",
        "Content-Type": "application/json",
        "xi-api-key": ELEVEN_API_KEY
    }
    payload = {
        "text": text,
        "model_id": ELEVEN_MODEL_ID,
        "voice_settings": {
            "stability": ELEVEN_STABILITY,
            "similarity_boost": ELEVEN_SIMILARITY,
            "style": ELEVEN_STYLE,
            "use_speaker_boost": True
        },
        "generation_config": {
            "voice_speed": ELEVEN_SPEECHRATE
        }
    }
    s = _ensure_eleven_session()
    r = s.post(ELEVEN_API_URL, headers=headers, json=payload, timeout=30)
    if not r.ok:
        raise RuntimeError(f"ElevenLabs HTTP {r.status_code}: {r.text}")

    with io.BytesIO(r.content) as bio:
        audio, sr = sf.read(bio, dtype="float32", always_2d=False)
    return audio, sr

def _chunk_text(text: str, max_len: int = 180):
    text = (text or "").strip()
    if not text:
        return
    if len(text) <= max_len:
        yield text
        return
    buf, cur = [], 0
    parts = re.split(r"(\s+)", text)  # сохраняем пробелы
    for p in parts:
        if cur + len(p) > max_len and buf:
            yield "".join(buf).strip()
            buf, cur = [p], len(p)
        else:
            buf.append(p)
            cur += len(p)
    if buf:
        yield "".join(buf).strip()

def _tts_worker():
    # небольшой прогрев — чтобы первый ответ пришёл быстрее
    try:
        _ = _eleven_request(".")
    except Exception as e:
        print("TTS warmup error:", repr(e))

    while True:
        try:
            text = tts_queue.get()
            if text is None:
                break

            tts_playing.set()
            try:
                for chunk in _chunk_text(text, max_len=180):
                    if not chunk:
                        continue
                    audio, sr = _eleven_request(chunk)
                    sd.play(audio, sr)
                    sd.wait()
            finally:
                tts_playing.clear()

        except Exception as e:
            print("TTS error (ElevenLabs):", repr(e))
            print(traceback.format_exc())
            # Фоллбек на системный TTS (pyttsx3), если установлен
            try:
                tts_playing.set()
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty('rate', 190)
                eng.say(text)
                eng.runAndWait()
            except Exception as ee:
                print("Fallback TTS error:", repr(ee))
            finally:
                tts_playing.clear()

def speak_text_async(text: str):
    txt = (text or "").strip()
    if txt:
        tts_queue.put(txt)


# ===================== GPT (ответы) =====================

def get_ai_answer(user_text: str) -> str:
    try:
        # 1) добавляем в историю реплику пользователя
        _add_user_msg(user_text)

        # 2) просим модель ответить, учитывая ВСЮ историю
        out = _gpt_generate_with_history()

        if not out:
            out = "Не уверена, попробуй переформулировать 🤔"

        out = sanitize(out)

        # 3) добавляем ответ ассистента в историю
        _add_assistant_msg(out)

        # 4) чуть-чуть вайба, если совсем без эмодзи
        if not any(c in out for c in ['😊','😄','😎','🤔','👍','❤️','⚡','🎯','💖']):
            out += " 💖"
        return out
    except Exception as e:
        return f"Не могу связаться с моделью: {e}"



# ===================== СИСТЕМНЫЕ КОМАНДЫ =====================

def _open_steam():
    try:
        steam_path = r"C:\Program Files (x86)\Steam\steam.exe"
        if os.path.exists(steam_path):
            subprocess.Popen([steam_path], shell=True)
            return "Открываю Steam 🎮"
        return "Steam не найден ❌"
    except Exception:
        return "Ошибка открытия Steam ❌"

def _open_paint():
    subprocess.Popen("mspaint.exe", shell=True)
    return "Открываю Paint 🎨"

def _open_notepad():
    subprocess.Popen("notepad.exe", shell=True)
    return "Открываю Блокнот 📝"

def _open_calc():
    subprocess.Popen("calc.exe", shell=True)
    return "Открываю Калькулятор ➕"

def _time_now():
    return f"Сейчас {datetime.now().strftime('%H:%M:%S')} ⏰"

def _date_today():
    return f"Сегодня {datetime.now().strftime('%d.%m.%Y')} 📅"

def _mem_usage():
    memory = psutil.virtual_memory()
    return f"Память: {memory.percent}% использовано 💾"

def _cpu_usage():
    return f"Процессор: {psutil.cpu_percent()}% загрузки ⚡"

def _open_google_search(q: str):
    q = (q or "").strip()
    if q:
        webbrowser.open(f"https://www.google.com/search?q={q}")
        return f"Ищу в Google: {q} 🔍"
    return "Что искать? 🤔"

def _open_spotify():
    try:
        subprocess.Popen(["spotify.exe"], shell=True)
        return "Открываю Spotify 🎵"
    except Exception:
        webbrowser.open("https://open.spotify.com")
        return "Открываю Spotify в браузере 🎵"

def _open_discord():
    try:
        discord_path = rf"C:\Users\{os.getenv('USERNAME')}\AppData\Local\Discord\app-1.0.9005\Discord.exe"
        if os.path.exists(discord_path):
            subprocess.Popen([discord_path], shell=True)
            return "Открываю Discord 💬"
        else:
            webbrowser.open("https://discord.com/app")
            return "Открываю Discord в браузере 💬"
    except Exception:
        webbrowser.open("https://discord.com/app")
        return "Открываю Discord в браузере 💬"

def _open_cmd():
    subprocess.Popen("cmd.exe", shell=True)
    return "Открываю Командную строку ⌨️"

def _open_ps():
    subprocess.Popen("powershell.exe", shell=True)
    return "Открываю PowerShell 💻"

def _open_store():
    subprocess.Popen("ms-windows-store:", shell=True)
    return "Открываю Microsoft Store 🛒"

def _open_settings():
    subprocess.Popen("ms-settings:", shell=True)
    return "Открываю Параметры Windows ⚙️"

def _open_clock():
    subprocess.Popen("ms-clock:", shell=True)
    return "Открываю Часы ⏰"

def _open_youtube():
    webbrowser.open("https://youtube.com")
    return "Открываю YouTube 📺"

def _open_browser():
    webbrowser.open("https://google.com")
    return "Открываю Браузер 🌐"

def _open_explorer():
    subprocess.Popen("explorer", shell=True)
    return "Открываю проводник 📂"

def _open_recyclebin():
    subprocess.Popen("explorer shell:RecycleBinFolder", shell=True)
    return "Открываю корзину 🗑️"

def _clear_recyclebin():
    subprocess.Popen(["powershell", "-Command", "Clear-RecycleBin -Force"], shell=False)
    return "Корзина очищена 🗑️"

def _open_taskmgr():
    subprocess.Popen("taskmgr", shell=True)
    return "Открываю Диспетчер задач 📊"

def _minimize_all():
    subprocess.Popen('powershell -command "(new-object -com shell.application).minimizeall()"', shell=True)
    return "Сворачиваю все окна ➖"

def _undo_minimize_all():
    subprocess.Popen('powershell -command "(new-object -com shell.application).undoMinimizeall()"', shell=True)
    return "Разворачиваю окна 🔄"

def _open_chatgpt():
    webbrowser.open("https://chat.openai.com")
    return "Открываю сайт ChatGPT 🌐"

def _open_3utools():
    try:
        subprocess.Popen(r"C:\Program Files\3uTools\3uTools.exe", shell=True)
    except Exception:
        webbrowser.open("https://www.3u.com/")
    return "Пробую запустить 3uTools 📱"

def _wifi_off():
    try:
        subprocess.run(["netsh", "interface", "set", "interface", "Wi-Fi", "admin=disable"], check=True, timeout=10)
        return "Wi-Fi выключен 📶"
    except subprocess.TimeoutExpired:
        return "Команда выполнена ✅"
    except Exception as e:
        return f"Ошибка: {e} ❌"

def _wifi_on():
    try:
        subprocess.run(["netsh", "interface", "set", "interface", "Wi-Fi", "admin=enable"], check=True, timeout=10)
        return "Wi-Fi включён 📶"
    except subprocess.TimeoutExpired:
        return "Команда выполнена ✅"
    except Exception as e:
        return f"Ошибка: {e} ❌"

def _bt_off():
    try:
        subprocess.run(["sc", "stop", "bthserv"], check=True, timeout=10)
        return "Bluetooth выключен 🟠"
    except subprocess.TimeoutExpired:
        return "Команда выполнена ✅"
    except Exception as e:
        return f"Не удалось отключить Bluetooth: {e} ❌"

def _bt_on():
    try:
        subprocess.run(["sc", "start", "bthserv"], check=True, timeout=10)
        return "Bluetooth включён 🟢"
    except subprocess.TimeoutExpired:
        return "Команда выполнена ✅"
    except Exception as e:
        return f"Не удалось включить Bluetooth: {e} ❌"

def _change_voice_xenia():
    return "Голос ElevenLabs задан заранее (внешний голос управляется в коде)."

def _change_voice_baya():
    return "Голос ElevenLabs задан заранее (внешний голос управляется в коде)."


COMMANDS = {
    ("открой стим", "запусти стим", "с тим", "open steam"): _open_steam,
    ("открой paint", "краска", "paint", "mspaint"): _open_paint,
    ("блокнот", "notepad"): _open_notepad,
    ("калькулятор",): _open_calc,
    ("время", "сколько времени", "час"): _time_now,
    ("какая дата", "дата", "сегодня какое число"): _date_today,
    ("память", "ram", "оперативка"): _mem_usage,
    ("процессор", "cpu"): _cpu_usage,
    ("spotify", "спотифай", "споти фай", "спать и фай", "с пути фай", "споти фай"): _open_spotify,
    ("discord", "дискорд", "де скотт", "дискорд сервер", "диск корт", "диск орт",): _open_discord,
    ("cmd", "консоль", "терминал"): _open_cmd,
    ("powershell", "пауэр шелл", "пауэршелл"): _open_ps,
    ("store", "магазин"): _open_store,
    ("параметры", "настройки"): _open_settings,
    ("открой часы",): _open_clock,
    ("youtube", "ютуб"): _open_youtube,
    ("браузер", "интернет"): _open_browser,
    ("проводник", "explorer"): _open_explorer,
    ("открой корзину",): _open_recyclebin,
    ("очисти корзину", "почисти корзину"): _clear_recyclebin,
    ("диспетчер задач", "task manager", "taskmgr"): _open_taskmgr,
    ("сверни все", "minimize all"): _minimize_all,
    ("разверни все", "верни окна", "undo minimize", "открой все окна"): _undo_minimize_all,
    ("gpt", "чатгпт", "chatgpt"): _open_chatgpt,
    ("3utools", "3u tools"): _open_3utools,
    ("выключи wifi", "отключи wifi"): _wifi_off,
    ("включи wifi",): _wifi_on,
    ("выключи bluetooth", "отключи bluetooth", "выключи блютуз", "отключи блютуз", "bluetooth off", "bt off"): _bt_off,
    ("включи bluetooth", "вруби блютуз", "bluetooth on", "bt on"): _bt_on,
    ("смени голос ксения", "измени голос ксения"): _change_voice_xenia,
    ("смени голос", "измени голос", "сменить голос", "изменить голос"): _change_voice_baya,
}

def execute_system_command(raw_cmd: str):
    cmd = (raw_cmd or "").lower().strip()

    if any(w in cmd for w in ("отбой", "отключись", "выключись")):
        return "exit_program"

    if "найди" in cmd and ("в интернете" in cmd or "гугл" in cmd):
        query = cmd.replace("найди", "").replace("в интернете", "").replace("гугл", "").strip()
        return _open_google_search(query)

    if cmd.startswith("гугл"):
        query = cmd.replace("гугл", "", 1).strip()
        return _open_google_search(query)

    for triggers, handler in COMMANDS.items():
        if any(t in cmd for t in triggers):
            try:
                return handler()
            except Exception as e:
                return f"Ошибка: {e} ❌"

    return None


# ===================== UI =====================

class MainWindow(QMainWindow):
    append_text = pyqtSignal(str)

    def __init__(self, model_ready: bool):
        super().__init__()
        self.setWindowTitle("Клара — твой ассистент 😊")
        self.setGeometry(100, 100, 760, 640)

        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        app = QApplication.instance()
        if app:
            app.setStyle("Fusion")
            dark_palette = QPalette()
            dark_palette.setColor(QPalette.Window, QColor(45, 0, 75))
            dark_palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
            dark_palette.setColor(QPalette.Base, QColor(60, 0, 100))
            dark_palette.setColor(QPalette.AlternateBase, QColor(45, 0, 75))
            dark_palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
            dark_palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
            dark_palette.setColor(QPalette.Text, QColor(255, 255, 255))
            dark_palette.setColor(QPalette.Button, QColor(80, 0, 130))
            dark_palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
            dark_palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
            dark_palette.setColor(QPalette.Link, QColor(170, 85, 255))
            dark_palette.setColor(QPalette.Highlight, QColor(120, 0, 200))
            dark_palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
            app.setPalette(dark_palette)
            app.setStyleSheet("""
                QTextEdit {
                    background-color: #3C0064;
                    color: white;
                    border: 2px solid #6A0DAD;
                    border-radius: 10px;
                    padding: 10px;
                    font-size: 12px;
                }
                QLineEdit {
                    background-color: #3C0064;
                    color: white;
                    border: 2px solid #6A0DAD;
                    border-radius: 15px;
                    padding: 10px;
                    font-size: 14px;
                    selection-background-color: #8A2BE2;
                }
                QLineEdit:focus {
                    border: 2px solid #9370DB;
                }
            """)

        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Здесь будут ваши диалоги с Кларой...")

        self.input = QLineEdit()
        self.input.setPlaceholderText("Напишите вопрос или скажите «Клара»...")

        layout.addWidget(self.log)
        layout.addWidget(self.input)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.append_text.connect(self._log_message)
        self.input.returnPressed.connect(self._send_text_command)

        self._setup_tray()

        self._log_message("Клара запущена! 😊")
        if model_ready:
            self._log_message("Скажите «Клара» для активации голосового режима 🎤")
        else:
            self._log_message("Голосовой режим недоступен: модель не загружена. Текстовый режим 📝")

    def _setup_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray_icon = QSystemTrayIcon(self)
        if os.path.exists(ICON_PATH):
            self.tray_icon.setIcon(QIcon(ICON_PATH))
        tray = QMenu()

        act_show = QAction("Показать", self)
        act_show.triggered.connect(self.show)
        tray.addAction(act_show)

        act_hide = QAction("Свернуть в трей", self)
        act_hide.triggered.connect(self.hide)
        tray.addAction(act_hide)

        act_exit = QAction("Выход", self)
        act_exit.triggered.connect(self._quit_app)
        tray.addAction(act_exit)

        self.tray_icon.setContextMenu(tray)
        self.tray_icon.activated.connect(self._tray_icon_activated)
        self.tray_icon.show()

    def _tray_icon_activated(self, reason):
        if reason == QSystemTrayIcon.DoubleClick:
            self.show()

    def _quit_app(self):
        play_end_sound()
        tts_queue.put(None)
        QTimer.singleShot(120, QApplication.quit)

    def closeEvent(self, event):
        event.ignore()
        self.hide()
        if hasattr(self, "tray_icon"):
            self.tray_icon.showMessage(
                "Клара 😊",
                "Ассистент свернут в трей. Для выхода используйте меню в трее.",
                QSystemTrayIcon.Information,
                2000
            )

    def _log_message(self, msg: str):
        self.log.append(msg)
        self.log.ensureCursorVisible()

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
                    QTimer.singleShot(0, self._quit_app)
                    return
                answer = sys_res
            else:
                answer = get_ai_answer(command)

            self.append_text.emit(f"Клара: {answer}")
            if not self.isVisible():
                show_notification(f"Клара: {answer}")
            speak_text_async(answer)

        except Exception as e:
            err = f"Ошибка: {e} ❌"
            self.append_text.emit(err)
            if not self.isVisible():
                show_notification(err)
        finally:
            is_processing.clear()
            if processing_notification:
                processing_notification.close()


# ===================== АУДИО / РАСПОЗНАВАНИЕ =====================

def audio_callback(indata, frames, time_info, status):
    """
    - глушим, когда идёт обработка команды (is_processing)
    - глушим, когда проигрывается TTS (tts_playing)
    - НЕ глушим во время is_listening — иначе сломаем диктовку
    """
    try:
        if is_processing.is_set() or tts_playing.is_set():
            return
        audio_queue.put(bytes(indata))
    except Exception:
        pass

def process_audio_loop(window: MainWindow, model: Model):
    if model is None:
        print("Vosk не готов")
        return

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

                    # Быстрый хоткей: «стим»
                    if ("стим" in text or "steam" in text) and not is_processing.is_set():
                        if not window.isVisible():
                            show_notification("Открываю Steam 🎮")
                        window.append_text.emit("Открываю Steam 🎮")
                        play_stop_sound()
                        threading.Thread(
                            target=window._process_command_thread,
                            args=("открой стим",),
                            daemon=True
                        ).start()
                        continue

                    # Активация
                    if (TRIGGER_WORD in text and
                        not is_processing.is_set() and
                        not is_listening.is_set()):

                        print("Активация")
                        play_activation_sound()
                        time.sleep(0.12)  # чтобы бип не попал в диктовку

                        is_listening.set()
                        if not window.isVisible():
                            show_notification("Слушаю? Говори. 🎤")
                        window.append_text.emit("Слушаю? Говори. 🎤")

                        command_recognizer = KaldiRecognizer(model, 16000)
                        command_text = ""
                        start_time = time.time()
                        silent_periods = 0

                        while time.time() - start_time < 6 and not is_processing.is_set():
                            try:
                                d = audio_queue.get(timeout=0.15)
                                if command_recognizer.AcceptWaveform(d):
                                    r = json.loads(command_recognizer.Result())
                                    part = (r.get('text') or "").strip()
                                    if part:
                                        command_text += " " + part
                                        print(f"Команда: {part}")
                                        silent_periods = 0
                                    else:
                                        silent_periods += 1
                                        if silent_periods > 3:
                                            play_why_sound()
                                            silent_periods = 0
                                else:
                                    silent_periods += 1
                                    if silent_periods > 3:
                                        play_why_sound()
                                        silent_periods = 0
                            except queue.Empty:
                                silent_periods += 1
                                if silent_periods > 3:
                                    play_why_sound()
                                    silent_periods = 0
                                continue

                        if command_text.strip():
                            final_command = command_text.strip()
                            if not window.isVisible():
                                show_notification(f"Вы: {final_command}")
                            window.append_text.emit(f"Вы: {final_command}")
                            play_stop_sound()
                            threading.Thread(
                                target=window._process_command_thread,
                                args=(final_command,),
                                daemon=True
                            ).start()
                        else:
                            if not window.isVisible():
                                show_notification("Не расслышала 🤔")
                            window.append_text.emit("Не расслышала 🤔")
                            play_why_sound()

                        is_listening.clear()

            else:
                silence_counter += 1
                if silence_counter > 10:
                    silence_counter = 0

        except queue.Empty:
            silence_counter += 1
            if silence_counter > 10:
                silence_counter = 0
            continue
        except Exception as e:
            print(f"Ошибка обработки аудио: {e}")
            is_processing.clear()
            is_listening.clear()


# ===================== MAIN =====================
def main():
    # Загружаем историю диалога (если есть)
    _load_history()
    # На всякий случай синхронизируем system-промпт, если ты его поменяешь в коде
    with _history_lock:
        if not messages_history or messages_history[0].get("role") != "system":
            messages_history[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
            _save_history()
        else:
            # если ты поменял SYSTEM_PROMPT — обновим первую запись
            if messages_history[0].get("content") != SYSTEM_PROMPT:
                messages_history[0]["content"] = SYSTEM_PROMPT
                _save_history()

def main():
    model_ready = setup_environment()
    model = None
    if model_ready:
        try:
            model = Model(VOSK_MODEL_PATH)
            print("Модель Vosk загружена!")
        except Exception as e:
            print(f"Ошибка загрузки Vosk: {e}")
            model_ready = False

    app = QApplication(sys.argv)
    window = MainWindow(model_ready=model_ready)

    # Запускаем TTS-воркер
    tts_thread = threading.Thread(target=_tts_worker, daemon=True)
    tts_thread.start()

    if model_ready and model:
        try:
            input_device = sd.default.device[0]
            devices = sd.query_devices()
            mic_name = devices[input_device]['name']
            print(f"Микрофон: {mic_name}")
            window.append_text.emit(f"Микрофон: {mic_name}")
            window.append_text.emit("Голосовой режим активирован 🎤")

            stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=8000,
                device=input_device,
                dtype='int16',
                channels=1,
                callback=audio_callback
            )

            audio_thread = threading.Thread(target=process_audio_loop, args=(window, model), daemon=True)
            audio_thread.start()

            with stream:
                window.show()
                sys.exit(app.exec_())

        except Exception as e:
            window.append_text.emit(f"Ошибка микрофона: {e}")
            window.append_text.emit("Проверьте подключение микрофона 🔌")
            window.append_text.emit("Работаю в текстовом режиме 📝")
            window.show()
            sys.exit(app.exec_())
    else:
        window.append_text.emit("Работаю в текстовом режиме 📝")
        window.show()
        sys.exit(app.exec_())


if __name__ == "__main__":
    main()
