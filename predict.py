import cv2 as cv
import numpy as np
from tensorflow import keras
import cv2 as cv
import matplotlib.pyplot as plt



class_names = ['PLane','Car','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']

model = keras.models.load_model("image_classifier.keras")

img = cv.imread("ImageClassifier/images/ship.jpg")
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

# resize to CIFAR10 size
img = cv.resize(img, (32, 32))

plt.imshow(img, cmap=plt.cm.binary)
plt.show()

prediction = model.predict(np.array([img])/255.0)
index = np.argmax(prediction)  # the index with highest prediction
print("prediction is ", class_names[index])