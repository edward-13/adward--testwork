import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import time

# === 视频路径 ===
VIDEO_PATH = '/home/adward/Desktop/RM_Project/test.mp4'

class ArmorDetector:
    """ 算法封装"""
    def __init__(self):
        # 卡尔曼滤波
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0], [0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.01

        # 相机参数 & 装甲板尺寸
        self.camera_matrix = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.double)
        self.dist_coeffs = np.zeros((5, 1))
        half_w, half_h = 135/2.0, 55/2.0
        self.obj_points = np.array([[-half_w, -half_h, 0], [half_w, -half_h, 0], 
                                    [half_w, half_h, 0], [-half_w, half_h, 0]], dtype=np.double)

    def process(self, frame):
        """ 处理一帧图像，返回处理后的图和距离 """
        dist_str = "SEARCHING..."
        h_img, w_img = frame.shape[:2]
        
        # 预处理
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([100, 43, 46]), np.array([125, 255, 255]))
        mask = cv2.dilate(mask, np.ones((3,3)))
        
        # 找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lights = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 10: continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            if w > h: w, h = h, w
            # 过滤倒影 (屏幕下方40%不要)
            if cy > h_img * 0.6: continue 
            if h/w > 1.2: lights.append({'rect':rect, 'cx':cx, 'cy':cy, 'h':h})

        lights.sort(key=lambda x: x['cx'])
        
        # 匹配
        best_target = None
        for i in range(len(lights)):
            for j in range(i+1, len(lights)):
                l1, l2 = lights[i], lights[j]
                if abs(l1['cy']-l2['cy']) > 20: continue
                ratio = abs(l1['cx']-l2['cx']) / ((l1['h']+l2['h'])/2)
                if 2.0 < ratio < 4.5:
                    best_target = (l1, l2)
                    break
            if best_target: break

        if best_target:
            l1, l2 = best_target
            # 画框
            box1 = np.int64(cv2.boxPoints(l1['rect']))
            box2 = np.int64(cv2.boxPoints(l2['rect']))
            cv2.drawContours(frame, [box1, box2], -1, (0, 255, 0), 2)
            cv2.line(frame, (int(l1['cx']), int(l1['cy'])), (int(l2['cx']), int(l2['cy'])), (0, 255, 255), 2)
            
            # PnP解算
            img_points = np.array([
                [l1['cx'], l1['cy'] - l1['h']/2], [l2['cx'], l2['cy'] - l2['h']/2],
                [l2['cx'], l2['cy'] + l2['h']/2], [l1['cx'], l1['cy'] + l1['h']/2]
            ], dtype=np.double)
            success, rvec, tvec = cv2.solvePnP(self.obj_points, img_points, self.camera_matrix, self.dist_coeffs)
            if success:
                dist = tvec[2][0] / 1000.0
                dist_str = f"{dist:.2f} m"
                
        return frame, dist_str

class RMClient:
    def __init__(self, root, video_source):
        self.root = root
        self.root.title("Adward's RoboMaster Command Center")
        self.root.geometry("1000x600")
        self.root.configure(bg="#2b2b2b") 

        # === 1. 初始化算法 ===
        self.detector = ArmorDetector()
        self.cap = cv2.VideoCapture(video_source)
        
        # === 2. 界面布局 ===
        # 左侧：视频
        self.video_frame = tk.Frame(root, bg="black", width=640, height=480)
        self.video_frame.pack(side=tk.LEFT, padx=10, pady=10)
        self.video_label = tk.Label(self.video_frame, bg="black")
        self.video_label.pack()

        # 右侧：数据
        self.data_panel = tk.Frame(root, bg="#2b2b2b")
        self.data_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 标题
        tk.Label(self.data_panel, text="OPERATOR SYSTEM", font=("Arial", 20, "bold"), 
                 bg="#2b2b2b", fg="#00ff00").pack(pady=20)

        # 距离显示 
        self.dist_var = tk.StringVar(value="NO TARGET")
        tk.Label(self.data_panel, text="TARGET DISTANCE:", font=("Arial", 12), 
                 bg="#2b2b2b", fg="white").pack(anchor="w")
        tk.Label(self.data_panel, textvariable=self.dist_var, font=("Courier", 40, "bold"), 
                 bg="#2b2b2b", fg="#00ffff").pack(pady=10)

        # 模拟血量 
        tk.Label(self.data_panel, text="ROBOT HP:", font=("Arial", 12), 
                 bg="#2b2b2b", fg="white").pack(anchor="w", pady=(20,0))
        self.hp_bar = ttk.Progressbar(self.data_panel, length=200, mode='determinate')
        self.hp_bar.pack(pady=5)
        self.hp_bar['value'] = 100

        # 状态日志
        tk.Label(self.data_panel, text="SYSTEM LOG:", font=("Arial", 12), 
                 bg="#2b2b2b", fg="white").pack(anchor="w", pady=(20,0))
        self.log_text = tk.Text(self.data_panel, height=10, width=30, bg="black", fg="#00ff00", font=("Courier", 10))
        self.log_text.pack(pady=5)
        self.log_msg("System initialized.")
        self.log_msg("Waiting for video...")

        # === 3. 启动更新循环 ===
        self.update()

    def log_msg(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)

    def update(self):
        ret, frame = self.cap.read()
        
        # 循环播放
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()

        if ret:
            # 1. 跑算法
            frame = cv2.resize(frame, (640, 480))
            processed_frame, dist_text = self.detector.process(frame)
            
            # 2. 更新右侧数据
            self.dist_var.set(dist_text)
            if "m" in dist_text: # 只有锁定的时候扣血
                current_hp = self.hp_bar['value']
                if current_hp > 0: self.hp_bar['value'] = current_hp - 0.5
            
            # 3. 转换图像给Tkinter显示
            img = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        # 每15毫秒刷新一次 (约60帧)
        self.root.after(15, self.update)

if __name__ == "__main__":
    root = tk.Tk()
    app = RMClient(root, VIDEO_PATH)
    root.mainloop()
