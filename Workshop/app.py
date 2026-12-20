#Gray Scale Image
import cv2
img = cv2.imread(r"C:\Users\Atharv\Pictures\God of War\ScreenShot-2026-3-8_13-36-29.png")
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Image", img)
cv2.imshow("Gray Image", imgGray)
cv2.waitKey(0)

#Blur Image
import cv2
img = cv2.imread(r"C:\Users\Atharv\Pictures\God of War\ScreenShot-2026-3-8_13-36-29.png")
imgBlur = cv2.GaussianBlur(img, (7, 7), 0)
cv2.imshow("Image", img)
cv2.imshow("Blur Image", imgBlur)
cv2.waitKey(0)

#Crop Image
import cv2
import numpy as np
img = cv2.imread(r"C:\Users\Atharv\Pictures\God of War\ScreenShot-2026-3-8_13-36-29.png")
print(img.shape)
img_cropped = img[0:150, 100:200]
cv2.imshow("Image", img)
cv2.imshow("Cropped Image", img_cropped)
cv2.waitKey(0)

#text on image
import cv2
img = cv2.imread(r"C:\Users\Atharv\Pictures\God of War\ScreenShot-2026-3-8_13-36-29.png")
cv2.putText(img, "Hello, OpenCV!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
cv2.imshow("Image", img)
cv2.waitKey(0)

#Drawing shapes on image
import cv2
import numpy as np
img = cv2.imread(r"C:\Users\Atharv\Pictures\God of War\ScreenShot-2026-3-8_13-36-29.png")
#Draw a rectangle
cv2.rectangle(img, (50, 50), (100, 100), (0, 255, 0), 3)
#Draw a circle
cv2.circle(img, (400, 400), 50, (255, 0, 0), -1)
cv2.imshow("Image", img)
cv2.waitKey(0)