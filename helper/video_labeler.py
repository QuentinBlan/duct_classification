import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button
import numpy as np

# Configuration
INPUT_FOLDER = "datasets_test/cable"  # Folder containing .avi files
OUTPUT_FOLDER = "datasets_test/cable/output"   # Output folder structure
FRAMES_PER_SECOND = 2               # Extract N frames per second (consistent time intervals)

CLASSES = [
    "Y_back_left",
    "Y_back_right",
    "Y_front_left",
    "Y_front_right",
    "Y_side_left",
    "Y_side_right",
    "45_left",
    "45_right",
    "90_left",
    "90_right",
    "T_side",
    "straight",
    "T_left",
    "T_right",
]

class VideoLabeler:
    def __init__(self, video_path, classes, output_base, frames_per_second):
        self.video_path = video_path
        self.classes = classes
        self.output_base = Path(output_base)
        self.frames_per_second = frames_per_second
        self.selected_class = None
        self.video_fps = None
        
    def read_fps_from_file(self):
        """Read FPS from corresponding txt file based on video timestamp"""
        # Extract timestamp from video filename
        # Expected format: nicla_output_YYYY-MM-DD_HH-MM-SS.avi
        # Corresponding: fps_YYYY-MM-DD_HH-MM-SS.txt
        video_name = self.video_path.stem  # Without extension
        
        # Try to find timestamp pattern in filename
        if "_" in video_name:
            parts = video_name.split("_")
            # Look for date-time pattern (last 2 parts typically)
            if len(parts) >= 2:
                timestamp = "_".join(parts[-2:])  # Get last 2 parts (date_time)
                fps_filename = f"fps_{timestamp}.txt"
                fps_path = self.video_path.parent / fps_filename
                
                if fps_path.exists():
                    try:
                        with open(fps_path, 'r') as f:
                            content = f.read().strip()
                            # Expected format: "FPS: 10.50"
                            if "FPS:" in content:
                                fps_str = content.split("FPS:")[1].strip()
                                fps = float(fps_str)
                                print(f"  Found FPS file: {fps_filename} (FPS: {fps:.2f})")
                                return fps
                    except Exception as e:
                        print(f"  Warning: Could not parse FPS file {fps_filename}: {e}")
        
        # Fallback: use video's reported FPS
        cap = cv2.VideoCapture(str(self.video_path))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        print(f"  Using video's reported FPS: {video_fps:.2f}")
        return video_fps if video_fps > 0 else 10.0  # Default to 10 if invalid
    
    def extract_sample_frames(self, num_samples=4):
        """Extract evenly distributed sample frames from video"""
        cap = cv2.VideoCapture(str(self.video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames < num_samples:
            num_samples = max(1, total_frames)
        
        indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)
        frames = []
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # Convert BGR to RGB for display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        
        cap.release()
        return frames
    
    def show_class_selector(self, sample_frames):
        """Display sample frames and class selector GUI"""
        fig = plt.figure(figsize=(14, 10))
        fig.canvas.manager.set_window_title(f"Label Video: {self.video_path.name}")
        
        # Display sample frames
        num_frames = len(sample_frames)
        for i, frame in enumerate(sample_frames):
            ax = plt.subplot(2, 2, i + 1)
            ax.imshow(frame)
            ax.set_title(f"Sample Frame {i + 1}")
            ax.axis('off')
        
        # Add class buttons
        button_height = 0.03
        button_width = 0.15
        buttons_per_row = 3
        rows_needed = (len(self.classes) + buttons_per_row - 1) // buttons_per_row
        
        self.buttons = []
        self.button_axes = []
        
        start_y = 0.02
        x_spacing = 0.02
        y_spacing = 0.01
        
        for i, class_name in enumerate(self.classes):
            row = i // buttons_per_row
            col = i % buttons_per_row
            
            x = 0.05 + col * (button_width + x_spacing)
            y = start_y + row * (button_height + y_spacing)
            
            ax_button = plt.axes([x, y, button_width, button_height])
            button = Button(ax_button, class_name, color='lightgray', hovercolor='lightblue')
            button.on_clicked(lambda event, cls=class_name: self.on_class_selected(cls, fig))
            
            self.buttons.append(button)
            self.button_axes.append(ax_button)
        
        # Add skip button
        skip_ax = plt.axes([0.75, 0.02, 0.2, 0.04])
        skip_button = Button(skip_ax, 'SKIP VIDEO', color='lightcoral', hovercolor='red')
        skip_button.on_clicked(lambda event: self.on_skip(fig))
        
        plt.tight_layout(rect=[0, 0.15 + rows_needed * (button_height + y_spacing), 1, 1])
        plt.show()
        
        return self.selected_class
    
    def on_class_selected(self, class_name, fig):
        """Handle class selection"""
        self.selected_class = class_name
        plt.close(fig)
    
    def on_skip(self, fig):
        """Skip this video"""
        self.selected_class = None
        plt.close(fig)
    
    def get_next_video_number(self, class_name):
        """Determine the next video number for the given class"""
        class_dir = self.output_base / class_name
        if not class_dir.exists():
            return 1
        
        # Find existing numbered subdirectories
        existing = [int(d.name) for d in class_dir.iterdir() 
                   if d.is_dir() and d.name.isdigit()]
        
        return max(existing) + 1 if existing else 1
    
    def extract_and_save_frames(self, class_name):
        """Extract frames at regular time intervals and save to output folder"""
        video_num = self.get_next_video_number(class_name)
        output_dir = self.output_base / class_name / str(video_num)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Read FPS from file or video
        if self.video_fps is None:
            self.video_fps = self.read_fps_from_file()
        
        # Calculate frame interval to extract frames_per_second frames per second
        # If FPS=10 and we want 2 frames/sec, we take every 5th frame
        frame_interval = int(self.video_fps / self.frames_per_second)
        if frame_interval < 1:
            frame_interval = 1
        
        print(f"  Extracting {self.frames_per_second} frames/sec (1 every {frame_interval} frames)")
        
        cap = cv2.VideoCapture(str(self.video_path))
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Save every Nth frame based on calculated interval
            if frame_count % frame_interval == 0:
                frame_filename = output_dir / f"frame_{saved_count:06d}.png"
                cv2.imwrite(str(frame_filename), frame)
                saved_count += 1
            
            frame_count += 1
        
        cap.release()
        
        print(f"  Extracted {saved_count} frames to {output_dir}")
        return saved_count
    
    def process(self):
        """Main processing pipeline"""
        print(f"\nProcessing: {self.video_path.name}")
        
        # Extract sample frames
        print("  Extracting sample frames...")
        sample_frames = self.extract_sample_frames(num_samples=4)
        
        if not sample_frames:
            print("  ERROR: Could not extract frames from video")
            return False
        
        # Show GUI and get user selection
        print("  Waiting for user to select class...")
        selected_class = self.show_class_selector(sample_frames)
        
        if selected_class is None:
            print("  SKIPPED by user")
            return False
        
        print(f"  Selected class: {selected_class}")
        
        # Extract and save all frames
        print("  Extracting frames at interval...")
        self.extract_and_save_frames(selected_class)
        
        return True


def main():
    print("=" * 80)
    print("VIDEO LABELER AND FRAME EXTRACTOR")
    print("=" * 80)
    print(f"Input folder:      {INPUT_FOLDER}")
    print(f"Output folder:     {OUTPUT_FOLDER}")
    print(f"Frames per second: {FRAMES_PER_SECOND} (time-based intervals)")
    print(f"Number of classes: {len(CLASSES)}")
    print("=" * 80)
    
    # Find all .avi files
    input_path = Path(INPUT_FOLDER)
    if not input_path.exists():
        print(f"ERROR: Input folder does not exist: {INPUT_FOLDER}")
        return
    
    video_files = list(input_path.glob("*.avi"))
    
    if not video_files:
        print(f"No .avi files found in {INPUT_FOLDER}")
        return
    
    print(f"\nFound {len(video_files)} video file(s)")
    
    # Process each video
    processed = 0
    skipped = 0
    
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{len(video_files)}]", end=" ")
        
        labeler = VideoLabeler(video_path, CLASSES, OUTPUT_FOLDER, FRAMES_PER_SECOND)
        success = labeler.process()
        
        if success:
            processed += 1
        else:
            skipped += 1
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total videos:     {len(video_files)}")
    print(f"Processed:        {processed}")
    print(f"Skipped:          {skipped}")
    print(f"Output directory: {OUTPUT_FOLDER}")
    print("=" * 80)


if __name__ == "__main__":
    main()
