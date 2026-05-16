import cv2

VIDEO_PATH = "grid_videos/id23_vcd_priazn.mpg"  

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Could not open video.")
else:
    print("✅ Video opened successfully.")

ret, frame = cap.read()
if ret:
    print("✅ First frame read. Frame shape:", frame.shape)
else:
    print("❌ Could not read first frame.")

cap.release()
