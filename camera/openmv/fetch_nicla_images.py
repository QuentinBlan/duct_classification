import network
import socket
import sensor
import time
import struct
from machine import LED

led = LED("LED_RED")

SSID = "quentin_phone_12"
PASSWORD = "patatepatate"

nicla = network.WLAN(network.STA_IF)
nicla.active(True)
nicla.connect(SSID, PASSWORD)

print("Connecting to WiFi...")

timeout = 20  # seconds
start = time.time()
while not nicla.isconnected():
    print("Trying to connect...")
    time.sleep(1)
    if time.time() - start > timeout:
        print("Failed to connect!")
        break

if nicla.isconnected():
    print("Connected! IP:", nicla.ifconfig()[0])
else:
    print("Could not connect to Wi-Fi. Check hotspot or password.")


server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((nicla.ifconfig()[0], 8080))
server.listen(1)

print("Waiting for client connection...")

# Initialize camera
sensor.reset()
#sensor.set_pixformat(sensor.RGB565)  # Can be GRAYSCALE
sensor.set_pixformat(sensor.GRAYSCALE)  # Can be GRAYSCALE
sensor.set_framesize(sensor.VGA)  # QVGA 320x240, VGA higher
sensor.skip_frames(time=2000)

print("Camera ready!")

while True:
    conn, addr = server.accept()
    print("Client connected:", addr)

    try:
        while True:
            led.on()
            img = sensor.snapshot()
            img_bytes = img.compress(quality=75).bytearray()
            size = len(img_bytes)

            # Send 4-byte size header first
            conn.sendall(struct.pack(">I", size))
            # Send actual image bytes
            conn.sendall(img_bytes)
    except Exception as e:
        print("Connection lost:", e)

    led.off()
    time.sleep(0.1)

    conn.close()
    print("Client disconnected")
