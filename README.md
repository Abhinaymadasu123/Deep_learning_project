<<<<<<< HEAD
# 📈 Dynamic Digital Advertising Platform Powered by Real-Time Vision AI

## 🧐 Problem Statement

In high-traffic public spaces like **shopping malls, airports,
hospitals, train stations, and exhibition halls**, digital display
screens are commonly used to showcase advertisements. Brands pay
significant amounts to display their content on these screens in fixed
time slots.

However, this **static time-based scheduling lacks context-awareness**,
leading to irrelevant ads being displayed to the wrong audience (e.g.,
beauty product ads when only men are present).

This results in: - ❌ Wasted ad impressions - ❌ Reduced engagement - ❌
Lower return on investment (ROI) for advertisers

------------------------------------------------------------------------

## 🌟 Why We Built This

We developed a **real-time, vision-powered intelligent advertising
system** that dynamically selects and displays ads based on the detected
audience in front of the screen.

Using **computer vision + deep learning**, our system ensures: - ♂️
Male-dominant groups → male-relevant ads - ♀️ Female-dominant groups →
female-focused ads - 🧠 Equal or mixed groups → neutral/general ads

This leads to:\
✔️ Higher relevance and engagement\
✔️ Smarter ad allocation\
✔️ Better monetization for digital signage networks

> ⚠️ **Note:** Due to current dataset constraints, the system supports
> ads for **male, female, and equal (mixed groups)**. In the future,
> with more diverse datasets, it can be extended to include categories
> such as **elderly, children, etc.**

------------------------------------------------------------------------

## 🧬 How We Built It

### 🎥 Step 1: Extracting People from Video

-   Used a surveillance-style video containing people in a public
    environment\
-   Applied **YOLOv8m (Ultralytics)** to detect persons \
-   Cropped out individuals with OpenCV for further classification

### 📄 Step 2: Manual Labeling & Augmentation

-   Manually sorted cropped images into `male/` and `female/` folders\
-   Performed data augmentation: flip, grayscale, rotation,
    brightness/contrast, blur\
-   Balanced dataset between male and female classes

### 🧠 Step 3: Gender Classification Model

-   Built a **ResNet50V2 CNN from scratch** (no pre-trained weights)\
-   Determined input shape `(108x65)(custom avg height and width)` by calculating **average
    dimensions** of cropped images\
-   Trained with TensorFlow/Keras using Adam optimizer + Binary
    Crossentropy loss\
-   Applied callbacks (`EarlyStopping`, `ReduceLROnPlateau`)\
-   Exported model as `.keras` and converted to `.tflite` for
    lightweight inference

------------------------------------------------------------------------

## 📁 Project Structure

    ADVERTISING_WITH_AI/
    ├── advertisements/                  # Advertisement images for insertion
    │   ├── common.jpeg
    │   ├── file_1.jpg
    │   └── file_2.jpg
    │
    ├── output/                          # Stores processed output videos
    │   └── output.avi
    │
    ├── videos/                          # Input videos for testing
    │   └── mall_people.mp4
    │
    ├── weights/                         # Pre-trained weights and models
    │   ├── image_classification/
    │   │   └── resnet50V2_Scratch(sequential)_gender_fp16.tflite
    │   └── object_detection/
    │       └── yolov8m.pt
    │
    ├── __pycache__/                     # Auto-generated cache files
    ├── annotations.json                 # ROI polygon points (generated from ROI tool)
    ├── finding_hw.py                    # Utility script
    ├── generate_roi.py                  # ROI generation tool
    ├── module.py                        # Main pipeline (YOLO + classifier + ad logic)
    ├── run.py                           # Entrypoint script
    ├── requirements.txt                 # Dependencies
    └── README.md                        # Documentation

------------------------------------------------------------------------

## 🚀 System Overview

The solution consists of **three main modules**:

### 1. 🔹 ROI Generator (`generate_roi.py`)

-   Lets user define **Region of Interest (ROI)** by clicking 4 points
    (clockwise)\
-   Saves polygon to `annotations.json`\
-   Controls:
    -   Left Click → Select points\
    -   `r` → Reset\
    -   `q` → Save

### 2. 🧠 Main Pipeline (`module.py`)

-   Loads video + ROI polygon\
-   Detects people inside ROI using YOLOv8m\
-   Classifies gender with `.tflite` model\
-   Displays targeted ads:
    -   Female \> Male → `female_ad.jpg`\
    -   Male \> Female → `male_ad.jpg`\
    -   Equal → `neutral_ad.jpg`\
-   Ads remain for **2--3 seconds** to avoid flicker\
-   Output saved in `output/output.avi`

### 3. ▶️ Run Script (`run.py`)

-   Ties everything together\
-   Loads video, ROI, YOLOv8 + classification model\
-   Executes full pipeline

**Code Snippet**

![alt text](pc1.png)

  

------------------------------------------------------------------------

## 📦 Installation & Setup

To set up this project on your **local system** (Windows PowerShell or
VS Code terminal):

``` bash
# 1. Clone the repository
git clone https://github.com/Mahendra1805/Dynamic_Digital_Ads_Vision_AI.git

# 2. Navigate into the project folder
cd Dynamic_Digital_Ads_Vision_AI

# 3. Create a Conda environment(can give a custom name in place of myenv)
conda create -n myenv python=3.12.11

# 4. Activate the environment
conda activate myenv

# 5. Install dependencies
pip install -r requirements.txt

# 6. Generate ROI from video
python generate_roi.py --video_path .\videos\mall_people.mp4

# 7. Run the main pipeline
python run.py --video_path .\videos\mall_people.mp4 --json_path "annotations.json"
```

✅ **In short:**\
1. Get the code\
2. Enter project folder\
3. Create Python env\
4. Activate env\
5. Install requirements\
6. Mark ROI on video\
7. Run system with video + ROI

------------------------------------------------------------------------

## 📷 Sample Output

![alt text](pc2.gif)

------------------------------------------------------------------------


=======
# Deep_learning_project
>>>>>>> 3a6c3e4b55c9d66f74bcaef68c79cb848dd594bc
