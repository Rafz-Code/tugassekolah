import cv2
import mediapipe as mp
from gtts import gTTS
import pygame
import threading
import time
import os
import warnings

warnings.filterwarnings("ignore")

# --- 1. Inisialisasi Pygame Mixer ---
pygame.mixer.init()

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# --- 2. Kamus Teks & File Audio untuk Perkenalan ---
# Format: { "Nama_Gesture": "Teks yang diucapkan" }
AUDIO_DICTIONARY = {
    "Halo": "Halo!",
    "Nama saya": "Nama saya!",
    "Rafzz": "Rafzz!",
    "Terimakasih": "Terima kasih!"
}

# --- 3. Proses Pre-load (Unduh semua suara di awal agar ANTI-MACET) ---
print("Menyiapkan dan mengoptimalkan audio perkenalan... Mohon tunggu.")
for gesture_name, text in AUDIO_DICTIONARY.items():
    filename = f"voice_{gesture_name.replace(' ', '_').lower()}.mp3"
    if not os.path.exists(filename):
        # Membuat file mp3 jika belum ada
        tts = gTTS(text=text, lang='id')
        tts.save(filename)
print("Audio siap! Membuka kamera...")


# --- 4. Fungsi Memainkan Suara Bervolume Maksimal via Threading ---
def play_audio(gesture_name):
    filename = f"voice_{gesture_name.replace(' ', '_').lower()}.mp3"
    try:
        # Jika audio sedang memutar suara lain, stop dulu agar tidak tumpang tindih
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
            
        pygame.mixer.music.load(filename)
        pygame.mixer.music.set_volume(1.0) # Volume Maksimal 100%
        pygame.mixer.music.play()
    except Exception as e:
        print(f"Error audio: {e}")


# --- 5. Fungsi Deteksi Gesture Tangan (Logika Posisi Y) ---
def detect_gesture(landmarks):
    thumb_tip = landmarks.landmark[4].y
    index_tip = landmarks.landmark[8].y
    middle_tip = landmarks.landmark[12].y
    ring_tip = landmarks.landmark[16].y
    pinky_tip = landmarks.landmark[20].y

    index_mcp = landmarks.landmark[5].y
    middle_mcp = landmarks.landmark[9].y
    ring_mcp = landmarks.landmark[13].y
    pinky_mcp = landmarks.landmark[17].y

    # Gesture 1: "Halo" (Semua jari berdiri tegak)
    if (index_tip < index_mcp and middle_tip < middle_mcp and 
        ring_tip < ring_mcp and pinky_tip < pinky_mcp):
        return "Halo"

    # Gesture 2: "Nama saya" (Hanya telunjuk tegak)
    if (index_tip < index_mcp and middle_tip > middle_mcp and 
        ring_tip > ring_mcp and pinky_tip > pinky_mcp):
        return "Nama saya"

    # Gesture 3: "Rafzz" (Mengepal, semua ujung di bawah pangkal)
    if (index_tip > index_mcp and middle_tip > middle_mcp and 
        ring_tip > ring_mcp and pinky_tip > pinky_mcp):
        return "Rafzz"

    # Gesture 4: "Terimakasih" (Telunjuk & Kelingking tegak / Rock sign)
    if (index_tip < index_mcp and pinky_tip < pinky_mcp and 
        middle_tip > middle_mcp and ring_tip > ring_mcp):
        return "Terimakasih"

    return None


# --- 6. Program Utama (OpenCV & Mediapipe) ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_gesture = None
last_time = 0
jeda_suara = 2.0  # Durasi jeda kunci (detik) agar suara tidak berulang secara beruntun

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membuka kamera.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        # Deteksi kerangka tangan
        gesture = None
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hand_landmarks)

        # Logika eksekusi suara instan berbasis jeda waktu
        if gesture:
            current_time = time.time()
            # Jika ganti gerakan baru ATAU menahan gerakan lama melewati durasi jeda_suara
            if gesture != last_gesture or (current_time - last_time > jeda_suara):
                # Langsung panggil fungsi audio lewat jalur background (Thread)
                threading.Thread(target=play_audio, args=(gesture,), daemon=True).start()
                last_time = current_time
                last_gesture = gesture
        else:
            # Jika tangan keluar dari kamera, reset last_gesture agar bisa langsung merespons saat masuk lagi
            last_gesture = None

        # Tampilan kamera polos tanpa teks mengganggu
        cv2.imshow("Perkenalan Tangan Anti-Macet", frame)

        # Tekan tombol ESC untuk keluar
        if cv2.waitKey(1) & 0xFF == 27:
            break

# Bersihkan sistem setelah selesai
cap.release()
cv2.destroyAllWindows()

# Menghapus file sampah audio .mp3 yang digenerate tadi
print("Membersihkan file temporary audio...")
for file in os.listdir("."):
    if file.startswith("voice_") and file.endswith(".mp3"):
        try:
            os.remove(file)
        except:
            pass
print("Selesai!")