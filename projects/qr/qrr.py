import cv2

def main():
    cap = cv2.VideoCapture(0)
    detector = cv2.QRCodeDetector()

    print("Starting QR scanner... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Detect and decode
        data, bbox, _ = detector.detectAndDecode(frame)

        if bbox is not None:
            # Draw bounding box
            for i in range(len(bbox)):
                point1 = tuple(map(int, bbox[i][0]))
                point2 = tuple(map(int, bbox[(i + 1) % len(bbox)][0]))
                cv2.line(frame, point1, point2, (0, 255, 0), 2)

            if data:
                print("Decoded Data:", data)
                cv2.putText(frame, data, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

        cv2.imshow("QR Code Scanner", frame)

        # Press q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()