import cv2 as cv #cv for computer vision
import mediapipe as mp

mpHands = mp.solutions.hands #referring hands from mp
hands = mpHands.Hands(max_num_hands=1) #only 1 hand is detected
mpDraw = mp.solutions.drawing_utils #defining 1 var mpDraw to draw lines using drawing_utils

cam = cv.VideoCapture(0) #accessing the cam by videocapture inside cv as parameter 0 0=id of cam

while True:
    success,frame = cam.read() #cam is read,return two msg 1.success or return 0 as failure
    
    if success: #if return is success  or 1 as true code works
        frame = cv.flip(frame,1) #cv.flip is flipping frame from front cam or mirror display (left to right)
        h,w,c = frame.shape #frame=initial image, taking height width and channel number from the initial image using frame.shape
        frame_rgb = cv.cvtColor(frame,cv.COLOR_BGR2RGB) #taking image color from the computer vision , changing bgr to rgb from the image
        results = hands.process(frame_rgb) #here  the landmarks are created in the hand joint alsso known as keypoints

        if results.multi_hand_landmarks: #
            print(results.multi_hand_landmarks) #to print x,y,z value of the hand
            for handLms in results.multi_hand_landmarks:
                mpDraw.draw_landmarks(frame,handLms,mpHands.HAND_CONNECTIONS) #drawing 
                
                
        cv.imshow('frame',frame) #displa the image
        if cv.waitKey(1) & 0xFF == ord('d'): #to close the camera we are using d button in the keyboard
            break # to break the while loop

cam.release()  #release the camera hardware
cv.destroyAllWindows() #close all windows
