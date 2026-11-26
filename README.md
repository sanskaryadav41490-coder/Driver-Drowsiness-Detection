
# Driver Drowsiness Detection System

## Overview
The Driver Drowsiness Detection System is a Python-based computer vision project that detects driver fatigue by monitoring eye movements through a webcam.

## Objectives
- Monitor driver eye movements.
- Detect prolonged eye closure.
- Identify signs of drowsiness.
- Generate audio and visual alerts.

## Technologies Used
- Python
- OpenCV
- MediaPipe
- NumPy

## Key Features
- Real-time face monitoring
- Eye Aspect Ratio (EAR) calculation
- Drowsiness detection
- Audio warning system
- Live detection status

## Installation

1. Clone the repository:
   git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder.

3. Install dependencies:
   pip install -r requirements.txt

4. Run the application:
   python main.py

## Working Methodology
1. Webcam captures the driver's face.
2. MediaPipe detects facial landmarks.
3. Eye Aspect Ratio is calculated.
4. Eye closure is monitored.
5. Warning is generated when prolonged closure is detected.

## Author
Your Name

## Project Type
Academic Project
