import cv2
from deepface import DeepFace

# Start webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    try:

        # Analyze face
        results = DeepFace.analyze(
            frame,
            actions=['age', 'gender'],
            enforce_detection=False
        )

        # DeepFace sometimes returns list
        if isinstance(results, list):
            results = results[0]

        age = results['age']
        gender = results['dominant_gender']

        label = f"{gender}, {age}"

        cv2.putText(
            frame,
            label,
            (30,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    except:
        pass

    cv2.imshow("Age & Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()