import pickle  # 用于加载训练好的模型
import cv2      # OpenCV，用于视频读取与图像处理
import mediapipe as mp  # Mediapipe，用于人体姿态识别
import numpy as np
import pandas as pd

# 初始化 Mediapipe 的绘图工具和姿态识别模块
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

with open('body_language.pkl', 'rb') as f:
    # 初始化姿态识别模型，设置检测与跟踪的置信度
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        model = pickle.load(f)  # 加载训练好的分类模型

        # -----------------------
        # 使用视频文件
        cap = cv2.VideoCapture('show.mp4')
        # 启用摄像头）
        # cap = cv2.VideoCapture(0)
        # -----------------------

        # 循环读取每一帧
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:  # 如果成功读取到视频帧
                # 将 BGR 图像转换为 RGB，供 Mediapipe 处理
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False  # 设置不可写，提升性能

                # Mediapipe 姿态识别
                results = pose.process(image)

                # 转回 BGR，以便 OpenCV 显示
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                # 绘制人体关键点及骨架
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),  # 关节点颜色
                    mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)   # 骨架连线颜色
                )

                # 显示视频帧
                cv2.imshow("", image)

                try:
                    # 将关键点数据提取为 numpy 数组
                    poseland = results.pose_landmarks.landmark
                    pose_row = list(np.array(
                        [[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in poseland]
                    ).flatten())
                    X = pd.DataFrame([pose_row])  # 转为 DataFrame，供模型预测

                    # 使用模型预测身体语言类别
                    body_language_class = model.predict(X)[0]
                    # 输出每个类别的概率
                    body_language_prob = model.predict_proba(X)[0]
                    print(body_language_class, body_language_prob)

                except:  # 若某帧没有检测到姿态关键点，则跳过
                    pass

                # 按 'q' 键退出
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    break
            else:  # 视频读取结束
                break

# 释放资源
cap.release()
cv2.destroyAllWindows()
