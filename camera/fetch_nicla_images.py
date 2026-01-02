import socket
import struct
import numpy as np
import cv2
import time
import os

timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")

#NICLA_IP = "10.112.229.227"  # Update if needed
NICLA_IP = "172.20.10.3"  # Update if needed

PORT = 8080

# Ensure recording directory exists
os.makedirs("pacman_recordings", exist_ok=True)

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((NICLA_IP, PORT))

print("Connected to Nicla Vision!")

frame_count = 0
start_time = time.time()
out = None

try:
    while True:
        # Receive frame size
        size_data = client.recv(4)
        if not size_data:
            print("No size data received, ending stream.")
            break

        frame_size = struct.unpack(">I", size_data)[0]  # Network byte order (big-endian)
        print(f"Receiving frame {frame_count + 1}, expected size: {frame_size} bytes")

        if frame_size == 0:
            continue

        # Receive frame data
        frame_data = b""
        while len(frame_data) < frame_size:
            chunk = client.recv(frame_size - len(frame_data))
            if not chunk:
                print("Connection closed while receiving frame.")
                break
            frame_data += chunk

        if len(frame_data) != frame_size:
            print(f"Warning: Frame {frame_count + 1} is incomplete! ({len(frame_data)}/{frame_size} bytes)")
            continue

        # Convert frame to image
        np_arr = np.frombuffer(frame_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            print(f"Frame {frame_count + 1} could not be decoded.")
            continue

        # Show frame
        cv2.imshow("Nicla Vision Stream", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User requested exit via 'q'.")
            break

        # Save video
        if frame_count == 0:
            height, width, _ = frame.shape
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(f"pacman_recordings/nicla_output_{timestamp}.avi", fourcc, 10, (width, height))

        out.write(frame)
        frame_count += 1
        elapsed = time.time() - start_time
        fps = frame_count / elapsed  # cumulative average


except KeyboardInterrupt:
    print("\nKeyboard interrupt received. Exiting...")

finally:
    client.close()
    if out:
        out.release()
    cv2.destroyAllWindows()
    print("Stream ended, video saved.")
    if frame_count > 0:
        with open(f"pacman_recordings/fps_{timestamp}.txt", "w") as f:
            f.write(f"FPS: {fps:.2f}\n")
        print(f"Estimated FPS: {fps:.2f}")







