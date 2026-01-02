import socket
import struct
import numpy as np
import cv2
import time
import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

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

# =====================
# Inference setup (simplified)
# =====================

# Provide your trained model path and model type
MODEL_PATH = "trained_models/pipe_classifier_real_train_14_12_20251215_015633.pth" 
MODEL_TYPE = "shufflenet"  # options: "shufflenet" or "convnext"

# Hardcode class names in index order used during training
CLASSES = [
    "3way_y_junction_back_left",
    "3way_y_junction_back_right",
    "3way_y_junction_front_left",
    "3way_y_junction_front_right",
    "3way_y_junction_side_left",
    "3way_y_junction_side_right",
    "bend_45_left",
    "bend_45_right",
    "bend_90_left",
    "bend_90_right",
    "junction_side",
    "straight",
    "T_bend_left",
    "T_bend_right",
]

def build_model(model_type: str, num_classes: int):
    if model_type == 'convnext':
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    elif model_type == 'shufflenet':
        m = models.shufflenet_v2_x1_0(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    else:
        raise ValueError("MODEL_TYPE must be 'convnext' or 'shufflenet'")

num_classes = len(CLASSES)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(MODEL_TYPE, num_classes)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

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

        # Inference
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        import PIL.Image
        pil = PIL.Image.fromarray(rgb)
        input_tensor = preprocess(pil).unsqueeze(0).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        pred_class = CLASSES[pred_idx.item()]

        # Overlay results
        display = frame.copy()
        text = f"Pred: {pred_class} ({conf.item()*100:.1f}%) | {infer_ms:.1f} ms"
        cv2.putText(display, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow("Nicla Vision Stream", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User requested exit via 'q'.")
            break

        # Save video
        if frame_count == 0:
            height, width, _ = frame.shape
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(f"pacman_recordings/nicla_output_{timestamp}.avi", fourcc, 10, (width, height))

        out.write(display)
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







