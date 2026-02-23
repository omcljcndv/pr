import cv2
import tkinter as tk
from PIL import Image, ImageTk
import time
import numpy as np

# استيراد ميديا بايب بطريقة تضمن التحميل الصحيح
try:
    import mediapipe as mp
    from mediapipe.python.solutions import face_mesh as mp_face_mesh
    print("✅ تم تحميل المكتبات بنجاح!")
except ImportError as e:
    print(f"❌ خطأ في التحميل: {e}")

class SmartStudyBuddy:
    def __init__(self):
        self.root = tk.Tk()
        self.root.geometry("150x150+1200+50") 
        self.root.overrideredirect(True)      
        self.root.attributes("-topmost", True) 
        self.root.attributes("-transparentcolor", "white") 
        self.root.config(bg="white")

        self.label = tk.Label(self.root, text="😊", font=("Segoe UI Emoji", 70), bg="white")
        self.label.pack(expand=True)

        self.label.bind("<Button-3>", lambda e: self.root.withdraw()) 
        self.label.bind("<B1-Motion>", self.move_window)

        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.cap = cv2.VideoCapture(0)
        self.sleepy_start = None
        self.update_app()
        self.root.mainloop()

    def move_window(self, event):
        self.root.geometry(f"+{event.x_root}+{event.y_root}")

    def get_ear(self, landmarks, eye_indices):
        points = [landmarks[i] for i in eye_indices]
        p2_p6 = np.linalg.norm(np.array([points[1].x, points[1].y]) - np.array([points[5].x, points[5].y]))
        p3_p5 = np.linalg.norm(np.array([points[2].x, points[2].y]) - np.array([points[4].x, points[4].y]))
        p1_p4 = np.linalg.norm(np.array([points[0].x, points[0].y]) - np.array([points[3].x, points[3].y]))
        return (p2_p6 + p3_p5) / (2.0 * p1_p4)

    def update_app(self):
        ret, frame = self.cap.read()
        if not ret: 
            self.root.after(10, self.update_app)
            return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        current_emoji = "😊" 

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            ear = (self.get_ear(landmarks, [33, 160, 158, 133, 153, 144]) + 
                   self.get_ear(landmarks, [362, 385, 387, 263, 373, 380])) / 2.0
            
            mouth_dist = landmarks[14].y - landmarks[13].y
            
            if ear < 0.18: 
                current_emoji = "😉"
                if self.sleepy_start is None: self.sleepy_start = time.time()
                if time.time() - self.sleepy_start > 1.5: current_emoji = "😴"
            else:
                self.sleepy_start = None
                if mouth_dist > 0.05: current_emoji = "😲"
                elif landmarks[61].y > landmarks[0].y and landmarks[291].y > landmarks[0].y:
                    current_emoji = "😟"

        self.label.config(text=current_emoji)
        self.root.after(30, self.update_app)

if __name__ == "__main__":
    SmartStudyBuddy()