import sys
sys.path.insert(0, '/data-mount/data-mount/opticalflow')
from opticalflow import process_video, load_config

# Load configuration
config = load_config('opticalflow_config.yaml')
if config is None:
    print("Warning: Config file not found. Using default values.")
    config = None

# Process the specific video
video_path = '/data-mount/data-mount/opticalflow/videos/760425CAM1721340662_1754008031000_realtime.mp4'
output_dir = 'single_video_output'

print(f"Running opticalflow.py on: {video_path}\n")
# Pass config to process_video - it will use resize_width from config (or None if not in config)
process_video(video_path, output_dir, config=config)

