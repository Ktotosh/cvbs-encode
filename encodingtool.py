import os
import tkinter as tk
from tkinter import filedialog
from PIL import Image
import numpy as np
import cv2
from pcm_lib import Writer
import cvbsgen

def load_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Couldnt open video {path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    
    target_fps = cvbsgen.TARGET_FPS
    if fps_in <= 0 or frame_count <= 0:
        duration = frame_count / (fps_in if fps_in > 0 else target_fps)
    else:
        duration = frame_count / fps_in

    target_frames = int(round(duration * target_fps))
    if target_frames <= 0:
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        cap.release()
        if len(frames) == 0:
            return []
        total_frames = int(round(len(frames) * (target_fps / (fps_in if fps_in > 0 else target_fps))))
        if total_frames <= 0:
            total_frames = len(frames)
        selected = []
        for i in range(total_frames):
            src_idx = int(round(i * (len(frames) / total_frames)))
            src_idx = min(src_idx, len(frames)-1)
            selected.append(frames[src_idx])
        return selected

    frames = []
    for n in range(target_frames):
        t = n / target_fps
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ret, frame = cap.read()
        if not ret:
            ret2, frame2 = cap.read()
            if not ret2:
                break
            else:
                frame = frame2
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    cap.release()
    return frames

def load_image_as_frames(path, repeat_count=1):
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    return [arr for _ in range(max(1, int(repeat_count)))]

def decode_extra_args(arg_string: str):
    defaults = [True, False, False, True, False] 
    arg_string = (arg_string or "").lower()
    result = []
    mapping = [
        ('y', True), ('n', False), # 1. Color
        ('y', True), ('n', False), # 2. Progressive
        ('y', True), ('n', False), # 3. Emph
        ('y', True), ('n', False), # 4. Filter
        ('y', True), ('n', False), # 5. NTSC-J
    ]
    
    for i in range(5):
        if i < len(arg_string):
            c = arg_string[i]
            if c == mapping[i*2][0]:
                result.append(mapping[i*2][1])
            elif c == mapping[i*2+1][0]:
                result.append(mapping[i*2+1][1])
            else:
                result.append(defaults[i])
        else:
            result.append(defaults[i])
    
    return tuple(result)

def main():
    print("---=== [ CVBS-ENCODE ] ===---")  
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Choose an image or video",
        filetypes=[("Media files", "*.jpg *.jpeg *.png *.bmp *.tiff *.mp4 *.avi *.mov *.mkv *.webp *.webm"), ("All files", "*.*")]
    )
    # MORE LOGOS
    logo_path = "sdntsc.png"
    logo_img = None
    if os.path.exists(logo_path):
        try:
            logo_img = Image.open(logo_path).convert("RGB")
            print("Logo sdntsc.png loaded successfully.")
        except Exception as e:
            print(f"Could not load logo: {e}")

    if not file_path:
        print("No file chosen")
        return

    sys_choice = input("Select standard (1 - NTSC, 2 - PAL, 3 - SECAM): ").strip()
    if sys_choice == "3":
        cvbsgen.set_video_system(secam=True)
    elif sys_choice == "2":
        cvbsgen.set_video_system(pal=True)
    else:
        cvbsgen.set_video_system(pal=False, secam=False)
        
    print("Input the frame count (only applies to static images). A full frame is 2 fields")
    frames_input = input("Frame count: ").strip()
    frames = int(frames_input) if frames_input else 1

    print("Input the sample format. Affects level accuracy, uint8 is enough in most cases")
    print("ima - (IMAADPCM) - 57.28mbps")
    print("uint8 - (PCMu8) - 114.56mbps")
    print("int16 - (PCMs16le) - 229.12mbps")
    print("float32 - (F32le) - 458.24mbps (NOT RECOMMENDED)")
    data_format = input("Data format (uint8/int16/float32/ima): ").strip().lower()

    file_type = input("File type (wav/raw): ").strip().lower()

    print("Extra flags:")
    print("1 - Enable color encoding [Y/N]")
    print("2 - Use progressive scan [Y/N]")
    print("3 - Filter and edge-emphasize Y [Y/N]")
    print("4 - Filter color components [Y/N]")
    print("5 - Use NTSC-J [Y/N]")
    eargs = input("Args: ").strip().lower()

    color, progress, emph, filt, ntscj = decode_extra_args(eargs)

    if ntscj:
        cvbsgen.IRE_BLACK = cvbsgen.IRE_BLANK

    ext = os.path.splitext(file_path)[1].lower()
    is_video = ext in ('.mp4', '.avi', '.mov', '.mkv') and (cv2 is not None)
    frames_rgb = []

    if cvbsgen.IS_SECAM:
        sys_name = "SECAM"
    elif cvbsgen.IS_PAL:
        sys_name = "PAL"
    else:
        sys_name = "NTSC"

    if is_video:
        print(f"Resampling to {cvbsgen.TARGET_FPS:.6f} fps")
        frames_rgb = load_frames(file_path)
        if len(frames_rgb) == 0:
            print("Couldnt extract frames")
            return
        print(f"Frames: {len(frames_rgb)}")
    else:
        frames_rgb = load_image_as_frames(file_path, repeat_count=frames)
        print(f"Image loaded. Will generate {len(frames_rgb)} frame(s) {sys_name}")

    est_seconds = len(frames_rgb) / cvbsgen.TARGET_FPS
    est_samples = est_seconds * cvbsgen.FS
    est_mb = est_samples / (1024**2)
    print(f"Estimated size: ~{est_mb:.1f} MB. (duration {est_seconds:.2f} s)")
    confirm = input("Continue? (y/n): ").strip().lower()
    if confirm != 'y':
        return

    ext_out = f".{file_type}" if file_type else ".wav"
    output_path = filedialog.asksaveasfilename(
        defaultextension=ext_out,
        filetypes=[(f"{file_type.upper()} files", f"*{ext_out}"), ("All files", "*.*")],
        title="Save"
    )
    if not output_path:
        return

    glob_sample = 0
    out_blocks = []

    total_frames = len(frames_rgb)
    for idx, frame_rgb in enumerate(frames_rgb):
        print(f"Processing frame {idx+1}/{total_frames} ...")

        cvbs_signal, glob_sample = cvbsgen.gen_frame(
            frame_rgb, 
            logo_img=logo_img, 
            color=color, 
            progress=progress, 
            emph=emph, 
            filt=filt, 
            glob_sample=glob_sample
        )
        
        out_blocks.append(cvbs_signal.astype(np.float32))

    ntsc_signal_all = np.concatenate(out_blocks).astype(np.uint8)

    if file_type == "wav":
        print(f"Saving WAV...")
        Writer.save_wav(output_path, ntsc_signal_all, int(cvbsgen.FS), data_format)
    else:
        print("Saving RAW...")
        data_to_save = np.clip(ntsc_signal_all, 0, 255).astype(np.uint8)
        with open(output_path, 'wb') as f:
            f.write(data_to_save.tobytes())

    print("Done. Output saved to:", output_path)

if __name__ == "__main__":
    main()
