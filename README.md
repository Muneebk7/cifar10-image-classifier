# CIFAR-10 Image Classifier

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify images into **10 categories** from the CIFAR-10 dataset.

---

## Classes

- Plane  
- Car  
- Bird  
- Cat  
- Deer  
- Dog  
- Frog  
- Horse  
- Ship  
- Truck  

---

## Project Structure


cifar10-image-classifier/
│
├── train_model.py # Script to train the CNN and save the model
├── predict.py # Script to test the model on custom images
├── image_classifier.keras # Trained CNN model
├── images/ # Example images for prediction
│ ├── car.jpg
│ └── plane.jpg
├── requirements.txt # Python dependencies
└── README.md


---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
2. Train the model (optional)
python train_model.py

This will train the CNN on CIFAR-10 and save the model as image_classifier.keras.

3. Predict on custom images
python predict.py

Make sure to put your images in the images/ folder and update the file name in predict.py.

Example Prediction
Prediction: Car
Technologies Used

Python 3

TensorFlow / Keras

OpenCV

NumPy

Matplotlib

Notes

The model is trained on a subset of CIFAR-10 (20,000 training images, 4,000 testing images) for faster training.

Because CIFAR-10 images are small (32×32), predictions on real photos may not always be accurate.