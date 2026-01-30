import cv2
import numpy as np

# === 参数设置 ===
TARGET_COLOR = 'blue'
VIDEO_SOURCE = 'test.mp4'

class ArmorSystem:
    def __init__(self):
        # 1. 卡尔曼滤波 (
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1,0,0,0], [0,1,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.01

        # 2. 相机内参
        self.camera_matrix = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.double)
        self.dist_coeffs = np.zeros((5, 1))
        
        # AM02 物理尺寸
        half_w = 135 / 2.0
        half_h = 55 / 2.0
        self.obj_points = np.array([
            [-half_w, -half_h, 0], 
            [ half_w, -half_h, 0], 
            [ half_w,  half_h, 0], 
            [-half_w,  half_h, 0]
        ], dtype=np.double)

    def process_image(self, frame):
        h_img, w_img = frame.shape[:2]
        
        # 1. 预处理
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([100, 43, 46])
        upper = np.array([125, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=2)

        # 2. 找所有灯条
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lights = []
        
        for cnt in contours:
            if cv2.contourArea(cnt) < 10: continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (w, h), angle = rect
            if w > h: w, h = h, w

            # 基本筛选
            if cy < h_img * 0.1: continue # 位于天花板上的不要
            if h / w > 1.2: # 必须长方形
                lights.append({'rect': rect, 'cx': cx, 'cy': cy, 'h': h})

        # 按 x 坐标排序，方便配对
        lights.sort(key=lambda x: x['cx'])

        # 3. 找出所有可能的装甲板 
        candidates = []
        
        for i in range(len(lights)):
            for j in range(i + 1, len(lights)):
                l1 = lights[i]
                l2 = lights[j]

                # === 几何条件检查 ===
                # 高度差不能太大
                if abs(l1['h'] - l2['h']) / max(l1['h'], l2['h']) > 0.4: continue
                # Y轴必须对齐
                if abs(l1['cy'] - l2['cy']) > (l1['h'] + l2['h']) / 2: continue
                
                # 宽高比检查 
                w_armor = abs(l1['cx'] - l2['cx'])
                h_avg = (l1['h'] + l2['h']) / 2
                ratio = w_armor / h_avg
                
                # 只允许标准比例通过
                if 2.0 < ratio < 4.5:
                    # 计算中心点
                    armor_cx = (l1['cx'] + l2['cx']) / 2
                    armor_cy = (l1['cy'] + l2['cy']) / 2
                    
                    # 存入列表：(分数(距离中心越近越好), 灯条1, 灯条2, 中心x, 中心y)
                    dist_score = abs(armor_cx - w_img/2)
                    candidates.append({
                        'l1': l1, 'l2': l2, 
                        'cx': armor_cx, 'cy': armor_cy, 
                        'score': dist_score
                    })

        # 4. 去除倒影 
        # 逻辑：如果两个装甲板 x 坐标很近，保留 y 坐标小的那个（上面的）
        
        final_armors = []
        # 先按 y 坐标从小到大排序（上面的排前面）
        candidates.sort(key=lambda x: x['cy'])
        
        for arm in candidates:
            is_reflection = False
            for existing in final_armors:
                # 如果水平距离很近 (< 30像素)
                if abs(arm['cx'] - existing['cx']) < 30:
                    # 既然已经有一个比我高(y更小)的了，那我肯定是倒影
                    is_reflection = True
                    break
            
            if not is_reflection:
                final_armors.append(arm)

        # 5. 绘制所有找到的真装甲板
        best_target = None
        min_dist_score = 99999

        for arm in final_armors:
            # 画出绿色矩形框 
            box1 = np.int64(cv2.boxPoints(arm['l1']['rect']))
            box2 = np.int64(cv2.boxPoints(arm['l2']['rect']))
            cv2.drawContours(frame, [box1], 0, (0, 255, 0), 1)
            cv2.drawContours(frame, [box2], 0, (0, 255, 0), 1)
            # 连线
            pt1 = (int(arm['l1']['cx']), int(arm['l1']['cy']))
            pt2 = (int(arm['l2']['cx']), int(arm['l2']['cy']))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 1)
            
            # 选出离屏幕中心最近的一个作为“锁定目标”
            if arm['score'] < min_dist_score:
                min_dist_score = arm['score']
                best_target = arm

        # 6. 对最佳目标进行解算和高亮
        if best_target:
            # 卡尔曼滤波
            self.kf.predict()
            self.kf.correct(np.array([[np.float32(best_target['cx'])], [np.float32(best_target['cy'])]]))

            # PnP 解算
            l1, l2 = best_target['l1'], best_target['l2']
            if l1['cx'] > l2['cx']: l1, l2 = l2, l1 # 确保左右顺序
            
            img_points = np.array([
                [l1['cx'], l1['cy'] - l1['h']/2], 
                [l2['cx'], l2['cy'] - l2['h']/2],
                [l2['cx'], l2['cy'] + l2['h']/2],
                [l1['cx'], l1['cy'] + l1['h']/2]
            ], dtype=np.double)
            
            success, rvec, tvec = cv2.solvePnP(self.obj_points, img_points, self.camera_matrix, self.dist_coeffs)
            
            if success:
                dist = tvec[2][0] / 1000.0
                # 用粗红线高亮锁定目标，区别于其他绿框
                cv2.line(frame, (int(l1['cx']), int(l1['cy'])), (int(l2['cx']), int(l2['cy'])), (0, 0, 255), 3)
                cv2.putText(frame, f"LOCKED: {dist:.2f}m", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame

if __name__ == '__main__':
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    rm = ArmorSystem()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.resize(frame, (800, 600))
        result = rm.process_image(frame)
        
        cv2.imshow("Adward Final System", result)
        if cv2.waitKey(30) == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
