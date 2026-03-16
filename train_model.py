
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, layers, models


(training_images, training_labels), (testing_images, testing_labels) = datasets.cifar10.load_data()
training_images = training_images / 255.0
testing_images = testing_images / 255.0              # we have scaled the pixels to make it between 0 and 1


class_names = ['PLane','Car','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']

# for i in range(16):
#     plt.subplot(4,4,i+1)
#     plt.xticks([])
#     plt.yticks([])
#     plt.imshow(training_images[i])
#     plt.xlabel(class_names[training_labels[i][0]])
    
# plt.show()


# now we will build

training_images = training_images[:20000]
training_labels = training_labels[:20000]       # i took only 20,000 as based on my resources 20k seems right
testing_images = testing_images[:4000]
testing_labels = testing_labels[:4000]

# Model is here having convolutional layers and the neural network for the final decision 

model = models.Sequential()
model.add(layers.Conv2D(32,(3,3), activation="relu", input_shape=(32,32,3)))
model.add(layers.MaxPooling2D(2,2))
model.add(layers.Conv2D(64, (3,3), activation="relu"))
model.add(layers.MaxPooling2D(2,2))
model.add(layers.Conv2D(64, (3,3), activation="relu"))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation="relu"))
model.add(layers.Dense(10, activation="softmax"))

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(training_images, training_labels, epochs=10, validation_data=(testing_images, testing_labels))


loss, accuracy = model.evaluate(testing_images, testing_labels)
print("Loss: ", loss)
print("Accuracy: ", accuracy)

model.save("image_classifier.keras")



