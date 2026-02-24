# 😷 Face Mask Detection System using CNN

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange.svg)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/Library-OpenCV-green.svg)](https://opencv.org/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-blue.svg)](https://www.kaggle.com/omkargurav/face-mask-dataset)

## 📌 Project Overview
This project implements a **Convolutional Neural Network (CNN)** to detect whether a person is wearing a face mask or not. In the wake of global health challenges, automated mask detection has become a crucial tool for public safety. This system achieves high accuracy using deep learning to classify images into two categories: **With Mask** and **Without Mask**.

## 📊 Dataset Information
The model is trained on the **Face Mask Dataset** sourced from Kaggle, which includes:
* **With Mask Images**: 3,725 samples
* **Without Mask Images**: 3,828 samples
* **Total Samples**: 7,553 images

## 🛠️ Technical Workflow
The system follows a standard deep learning pipeline for image classification:

1.  **Data Acquisition**: Automated downloading and extraction of the dataset using the Kaggle API.
2.  **Image Preprocessing**:
    * Resizing all images to a uniform size of **128x128 pixels**.
    * Converting images to NumPy arrays for processing.
    * **Scaling**: Normalizing pixel values to the range [0, 1] by dividing by 255.
3.  **Model Architecture**:
    * **Convolutional Layers**: Multiple layers to extract spatial features using ReLU activation.
    * **Pooling Layers**: MaxPooling to reduce dimensionality.
    * **Flattening**: Converting 2D features into a 1D vector.
    * **Dense Layers**: Fully connected layers with Dropout to prevent overfitting.
    * **Output Layer**: A Softmax layer providing probabilities for the two classes.
4.  **Training**: The model is compiled with the **Adam optimizer** and **Sparse Categorical Crossentropy** loss function.

## 📈 Performance Results
After 15 epochs of training, the model achieved significant accuracy:
* **Test Accuracy**: ~92.65%
* **Training Accuracy**: >98%

The project includes training and validation loss/accuracy plots to monitor convergence and detect potential overfitting.

## 🚀 Getting Started

### Prerequisites
Install the required libraries:
```bash
pip install tensorflow opencv-python matplotlib numpy scikit-learn pillow
