import cv2

print("OpenCV imported successfully!")

# this opens the camera
camera = cv2.VideoCapture(0)

# this gets the frame of the camera
frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    
    success, frame = camera.read() #success says if the read was successful and the frame is actually what it read

    if success:

        #turns the image into grey scale that way it can read the frame for faces
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(grey, scaleFactor = 1.1, minNeighbors = 5, minSize = (30,30))
    
        # this part marks the face that is sees in the video
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2) 

        cv2.imshow('Face Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    else:
        break

camera.release()
cv2.destroyAllWindows()

# We use Haar Cascade to read the face which is just a face finding model that is already in OpenCV
# It works by converting the fram into grawyscale and then detects the face