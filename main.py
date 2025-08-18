import argparse
import cv2
import mediapipe as mp

# read image
img_path = 'data/testImage.jpg'
no_face = 'data/noFace.png'
image = cv2.imread(img_path)

H, W, C = image.shape

args = argparse.ArgumentParser()
args.add_argument('--mode', default='image')
args.add_argument('-filePath', default=img_path)

args = args.parse_args()

def process_image(img, face_detection):
    H, W = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = face_detection.process(img_rgb)

    if out.detections:
        for detection in out.detections:
            location_data = detection.location_data
            bbox = location_data.relative_bounding_box

            x1, y1, w, h = bbox.xmin, bbox.ymin, bbox.width, bbox.height
            x1 = int(x1 * W)
            y1 = int(y1 * H)
            w = int(w * W)
            h = int(h * H)

            # blur faces
            img[y1:y1 + h, x1:x1 + w] = cv2.GaussianBlur(img[y1:y1 + h, x1:x1 + w], (99, 99), 30)
    return img

# detect faces
mp_face_detection = mp.solutions.face_detection
with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    if args.mode in ['image']:
        image = cv2.imread(args.filePath)
        image = process_image(image, face_detection)
        
        cv2.imshow("Face Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    elif args.mode in ['webcam']:
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam.")
                break
            frame = process_image(frame, face_detection)
            cv2.imshow("Face Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()