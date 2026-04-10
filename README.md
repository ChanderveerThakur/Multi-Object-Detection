# Multi-Object Detection and Tracking

## Overview
This project detects and tracks multiple objects (players) in a sports video using YOLOv8 and ByteTrack.

## Features
- Object detection using YOLOv8
- Persistent ID tracking using ByteTrack
- Annotated output video with bounding boxes and IDs

## Installation
pip install -r requirements.txt

## Usage
1. Place your video in the input folder
2. Run:
   python src/pipeline.py

## Output
Processed video will be saved in the output folder.

## Models Used
- YOLOv8 (Ultralytics)
- ByteTrack tracker

## Assumptions
- Only "person" class is relevant
- Moderate video quality

## Limitations
- ID switching in heavy occlusion
- Performance depends on video clarity