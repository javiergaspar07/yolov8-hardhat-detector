# 👷‍♂️ Industrial PPE Detection: YOLOv8 Hard Hat Tracker

## 📌 Project Overview
This project implements a computer vision model using the YOLOv8 architecture to automatically detect Personal Protective Equipment (PPE), specifically hard hats, in industrial environments. The goal is to enhance workplace safety by identifying whether workers are wearing their required headgear.

## 🛠️ Technologies Used
* **Python 3.10**
* **YOLOv8 (Ultralytics)** for object detection
* **OpenCV** for image and video processing
* **Roboflow API** for secure dataset management
* **python-dotenv** for environment variable protection

## 📂 Dataset
The model is trained on the "Hard Hat Universe" dataset, sourced via the Roboflow API. 
* **Classes:** `0: no_hardhat`, `1: hardhat`
* *Note: The dataset is not included in this repository to keep it lightweight. The provided script will download the required data securely via your own API key.*

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/javiergaspar07/yolov8-hardhat-detector.git](https://github.com/javiergaspar07/yolov8-hardhat-detector.git)
   cd yolov8-hardhat-detector