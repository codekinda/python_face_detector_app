import cv2

cam = cv2.VideoCapture(0)
#Load the Face Detection Model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

#Loop
while True:
    _, frame = cam.read() #Continuously grabs frames (images) from the camera.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    #Detects faces in the grayscale image.
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for(x, y, w, h) in faces:
        #Draws blue rectangles around detected faces.
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
    cv2.imshow('Face Detected', frame)
    if cv2.waitKey(1) == ord('q'):
        break
cam.release()
cv2.destroyAllWindows()
