import os
import sys
import time
import psutil
import cv2
import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Any
from transformers import AutoProcessor, AutoModel

# 1. Configurable zero-shot actions and prompt templates
ACTION_PROMPTS = {
    "OPEN_NOTEBOOK": [
        "A person opening a notebook",
        "A person opening a book on a table"
    ],
    "PICK_UP_PEN": [
        "A person picking up a pen",
        "A person holding a pen"
    ],
    "WRITE_IN_NOTEBOOK": [
        "A person writing in a notebook",
        "A person handwriting with a pen on paper"
    ],
    "PUT_DOWN_PEN": [
        "A person putting down a pen",
        "A person placing a pen on a table"
    ],
    "CLOSE_NOTEBOOK": [
        "A person closing a notebook",
        "A person closing a book"
    ]
}

MODEL_NAME = "microsoft/xclip-base-patch16-zero-shot"
NUM_FRAMES = 32
TARGET_CYCLES = 10

def create_synthetic_frame(frame_idx: int) -> np.ndarray:
    """Generate synthetic payload frame if physical camera is unavailable."""
    width, height = 640, 360
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (18, 14, 10)
    # Add grid and text
    cv2.putText(img, f"ASTRA SYNTHETIC VIDEO FEED (FRAME {frame_idx})", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 240, 255), 2)
    cv2.rectangle(img, (80, 80), (width - 80, height - 80), (180, 150, 0), 2)
    # Draw simulated motion
    x = int(120 + 200 * np.sin(frame_idx * 0.1))
    cv2.circle(img, (x, 180), 30, (0, 200, 255), -1)
    return img

def main():
    print("=" * 70)
    print("ASTRA: ZERO-SHOT HAR STANDALONE BENCHMARK (Microsoft X-CLIP)")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using compute device: {device} (CUDA Available: {torch.cuda.is_available()})")
    
    # 1. Load Model & Processor
    print(f"\n[Model Loader] Loading model '{MODEL_NAME}' from Hugging Face...")
    t0_load = time.time()
    try:
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device)
        model.eval()
        load_time = time.time() - t0_load
        print(f"[Model Loader] Successfully loaded in {load_time:.2f} seconds.")
    except Exception as e:
        print(f"[Model Loader Error] Failed to load model: {e}")
        sys.exit(1)
        
    process = psutil.Process()
    ram_mb = process.memory_info().rss / (1024 * 1024)
    print(f"[System] Process RAM Usage: {ram_mb:.1f} MB")

    # 2. Prepare Action Text Prompts
    action_keys = list(ACTION_PROMPTS.keys())
    all_prompts = []
    prompt_to_action = []
    for action_key, prompts in ACTION_PROMPTS.items():
        for p in prompts:
            all_prompts.append(p)
            prompt_to_action.append(action_key)
            
    print(f"[Prompts] Configured {len(action_keys)} actions with {len(all_prompts)} prompt variations:")
    for key, prompts in ACTION_PROMPTS.items():
        print(f"  - {key}: {prompts}")

    # 3. Initialize Camera 0
    print("\n[Camera] Opening Camera 0...")
    cap = cv2.VideoCapture(0)
    using_synthetic = False
    if not cap.isOpened():
        print("[Camera Warning] Camera 0 could not be opened. Using synthetic frame generator for benchmark.")
        using_synthetic = True
    else:
        print("[Camera] Camera 0 opened successfully.")

    latencies: List[float] = []
    fps_list: List[float] = []

    print("\n" + "=" * 70)
    print(f"Starting {TARGET_CYCLES} Temporal Inference Cycles...")
    print("=" * 70)

    try:
        for cycle in range(1, TARGET_CYCLES + 1):
            cycle_start = time.time()
            
            # Step A: Collect 32 temporal frames (sampling window)
            raw_frames = []
            
            for frame_idx in range(NUM_FRAMES):
                if not using_synthetic and cap.isOpened():
                    ret, frame_bgr = cap.read()
                    if not ret:
                        frame_bgr = create_synthetic_frame(frame_idx)
                else:
                    frame_bgr = create_synthetic_frame(frame_idx + cycle * NUM_FRAMES)
                
                # Convert BGR to RGB PIL Image
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                raw_frames.append(pil_img)
                time.sleep(0.01) # Small pacing

            # Step B: Preprocess & Run X-CLIP Inference
            t_infer_start = time.time()
            video_input = [raw_frames]
            
            inputs = processor(
                text=all_prompts,
                videos=video_input,
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                logits_per_video = outputs.logits_per_video # shape [1, num_prompts]
                probs = logits_per_video.softmax(dim=-1).squeeze(0).cpu().numpy()

            infer_latency_ms = (time.time() - t_infer_start) * 1000.0
            latencies.append(infer_latency_ms)

            # Step C: Aggregate prompt scores back to Action keys
            action_scores: Dict[str, float] = {act: 0.0 for act in action_keys}
            action_counts: Dict[str, int] = {act: 0 for act in action_keys}
            
            for score, act_key in zip(probs, prompt_to_action):
                action_scores[act_key] += float(score)
                action_counts[act_key] += 1
                
            # Average score across prompt templates
            for act_key in action_keys:
                if action_counts[act_key] > 0:
                    action_scores[act_key] /= action_counts[act_key]

            # Re-normalize action scores to sum to 1.0
            total_score = sum(action_scores.values())
            if total_score > 0:
                action_scores = {k: v / total_score for k, v in action_scores.items()}

            # Rank top candidate actions
            ranked = sorted(action_scores.items(), key=lambda x: x[1], reverse=True)
            top_action, top_score = ranked[0]

            total_cycle_time = time.time() - cycle_start
            effective_fps = NUM_FRAMES / total_cycle_time
            fps_list.append(effective_fps)

            print(f"\n[Cycle {cycle:02d}/{TARGET_CYCLES:02d}] Top Detected: '{top_action}' (Score: {top_score:.4f}) | Latency: {infer_latency_ms:.1f} ms | Cycle FPS: {effective_fps:.1f}")
            print("  Top 5 Ranked Candidate Actions:")
            for rank_idx, (act, sc) in enumerate(ranked[:5], 1):
                bar = "#" * int(sc * 30)
                print(f"    {rank_idx}. {act:<20} : {sc:.4f} | {bar}")

    finally:
        if cap and cap.isOpened():
            cap.release()

    # 4. Summary & Benchmark Analysis
    avg_latency = np.mean(latencies)
    min_latency = np.min(latencies)
    max_latency = np.max(latencies)
    avg_fps = np.mean(fps_list)
    final_ram_mb = process.memory_info().rss / (1024 * 1024)

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS & HONEST REPORT")
    print("=" * 70)
    print(f"- Model Name:              {MODEL_NAME}")
    print(f"- Model Loading Time:      {load_time:.2f} s")
    print(f"- Compute Device:          {device}")
    print(f"- CUDA Available:          {torch.cuda.is_available()}")
    print(f"- Frames per Window:       {NUM_FRAMES} frames")
    print(f"- Average Inference Time:  {avg_latency:.1f} ms (Min: {min_latency:.1f} ms, Max: {max_latency:.1f} ms)")
    print(f"- Effective Loop FPS:      {avg_fps:.1f} FPS")
    print(f"- Final Process RAM:       {final_ram_mb:.1f} MB")
    print(f"- Physical Camera Active:  {not using_synthetic}")
    print("=" * 70)

if __name__ == "__main__":
    main()
