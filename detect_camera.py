#!/usr/bin/env python3
"""
Real-time traffic cone detection using camera
"""

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import cv2
import argparse
from cone_detector import ConeDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='/dev/video0', help='Camera device')
    args = parser.parse_args()

    # Load detector
    print("Loading model...")
    detector = ConeDetector()

    # Open camera
    print(f"Opening camera {args.source}...")
    cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame")
                break

            # Detect cones
            results = detector.detect(frame)

            # Render results
            annotated_frame = detector.render(results)

            # Display
            cv2.imshow('Cone Detection', annotated_frame)
            cv2.waitKey(1)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
