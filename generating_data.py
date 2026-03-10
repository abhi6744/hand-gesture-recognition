# import mediapipe as mp
# import cv2 as cv
# import numpy as np #numerical python to convert to things to array
# import os

# mpHands = mp.solutions.hands
# hands = mpHands.Hands(max_num_hands=1)
# mpDraw = mp.solutions.drawing_utils

# data_points = []
# data_labels = []



# total_frames = 200 # <---- CHANGE FOR MAX FRAMES default 200
# video_root = 'train_videos/'

# for video_idx,video in enumerate(os.listdir(video_root)): #os using to access the floder
#     cam = cv.VideoCapture(video_root+video) #we are accessing the video path instead fo accessing camera
#     frame_count = 0 # we neeed to start the iteration from frame 0
#     while True:
#         success,frame = cam.read() 
#         if success:
#             frame = cv.flip(frame,1)
#             frame_rgb = cv.cvtColor(frame,cv.COLOR_BGR2RGB)
#             processed = hands.process(frame_rgb)
#             if processed.multi_hand_landmarks:
#                 for handLms in processed.multi_hand_landmarks:
#                     mpDraw.draw_landmarks(frame,handLms,mpHands.HAND_CONNECTIONS)
#                     xs = []
#                     ys = []
#                     for idx,lm in enumerate(handLms.landmark): #iterate over 21 keypoint
#                         xs.append(lm.x)
#                         ys.append(lm.y)
#                     data_points.append(xs+ys)
#                     data_labels.append(video_idx)
#                     frame_count+=1
#             cv.imshow('frame',frame)
#             if cv.waitKey(1) & 0xFF == ord('q'): #to close the cam
#                 break
#             if frame_count == total_frames:
#                 break
#         else:
#             break
#     print(video.split('.')[0],video_idx,frame_count)
#     cam.release()
#     cv.destroyAllWindows()
# #print(data_labels)
# np.save('data/data',data_points)
# np.save('data/labels',data_labels)




import mediapipe as mp
import cv2 as cv
import numpy as np
import os

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1)
mpDraw = mp.solutions.drawing_utils

data_points = []
data_labels = []

total_frames = 300  # Increased from 200 for more data
video_root = 'train_videos/'

for video_idx, video in enumerate(os.listdir(video_root)):
    cam = cv.VideoCapture(video_root + video)
    frame_count = 0
    while True:
        success, frame = cam.read()
        if success:
            frame = cv.flip(frame, 1)
            frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            processed = hands.process(frame_rgb)

            if processed.multi_hand_landmarks:
                for handLms in processed.multi_hand_landmarks:
                    mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)
                    xs = []
                    ys = []
                    for lm in handLms.landmark:
                        xs.append(lm.x)
                        ys.append(lm.y)
                    # Normalize points - min max scaling between 0 and 1 for each frame
                    xs = np.array(xs)
                    ys = np.array(ys)
                    xs = (xs - xs.min()) / (xs.max() - xs.min() + 1e-6)
                    ys = (ys - ys.min()) / (ys.max() - ys.min() + 1e-6)
                    data_points.append(xs.tolist() + ys.tolist())
                    data_labels.append(video_idx)
                    frame_count += 1

            cv.imshow('frame', frame)
            if cv.waitKey(1) & 0xFF == ord('q'):
                break

            if frame_count == total_frames:
                break
        else:
            break

    print(video.split('.')[0], video_idx, frame_count)
    cam.release()

cv.destroyAllWindows()

np.save('data/data', data_points)
np.save('data/labels', data_labels)
