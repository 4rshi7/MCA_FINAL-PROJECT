import torch
import cv2
import gc
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "vikhyatk/moondream2"
revision = "2024-08-26" 

# Load directly into 16-bit
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    trust_remote_code=True, 
    revision=revision,
    torch_dtype=torch.float16
).to("cuda")

tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

def extract_individual_frames(cap, start_frame, end_frame, num_frames=4):
    """Extracts individual frames from a specific segment of the video."""
    step = max(1, (end_frame - start_frame) // num_frames)
    frame_indices = [start_frame + (i * step) for i in range(num_frames)]
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            color_converted = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(color_converted))
            
    return frames

def storyboard_video(video_path, num_segments=3):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    segment_length = total_frames // num_segments
    print(f"Processing {video_path} in {num_segments} chronological segments...")
    
    full_summary = []
    
    for i in range(num_segments):
        start_frame = i * segment_length
        end_frame = start_frame + segment_length
        
        # Extract the 4 frames individually (don't stitch them)
        frames = extract_individual_frames(cap, start_frame, end_frame, num_frames=4)
        
        segment_story = []
        
        # Process each frame one by one at full resolution
        for frame_idx, img in enumerate(frames):
            enc_image = model.encode_image(img)
            prompt = "Describe exactly what the person in this frame is doing right now in one short sentence."
            
            description = model.answer_question(enc_image, prompt, tokenizer)
            segment_story.append(description)
            
            del enc_image
            torch.cuda.empty_cache()
            gc.collect() # Good practice to keep this from your original script
        
        # Combine the 4 frame descriptions into one cohesive timeline entry
        combined_description = " -> ".join(segment_story)
        
        start_time = int(start_frame // fps)
        end_time = int(end_frame // fps)
        
        timeline_entry = f"[{start_time}s - {end_time}s]: {combined_description}"
        full_summary.append(timeline_entry)
        print(f"Processed Segment {i+1}/{num_segments}...")

    cap.release()
    
    print("\n--- Detailed Video Storyboard ---")
    print("\n".join(full_summary))

# Increase num_segments if you need an even higher frame sampling rate!
storyboard_video("Arson005_x264.mp4", num_segments=2)