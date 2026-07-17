# cvbs-encode

## Overview
This is a software-defined Composite Video Baseband Signal (CVBS) encoder.  
It is highly modular as the signal is generated from separate elements (frames, lines, separate pulses).
SECAM not implemented yet. 

## Dependencies

### cvbsgen.py
- numpy
- scipy
- Pillow

### encodingtool.py & pcm_lib.py
- Pillow
- opencv-python
- numpy
- numba

## Usage
This encoder comes with a tool that takes videos or pictures and generates a signal. But frames can be generated manually.

Frame gen usage:
gen_frame(frame_rgb, logo_img=None, color=True, progress=False, emph=True, filt=False, glob_sample=0):
1. frame_rgb - the image to convert. It has to be a RGB numpy array  
   img = np.array(Image.open(path).convert("RGB")) for example
2. logo_img - will display any logo in the upper left corner of the image. It is not resized so make sure to resize it yourself
3. color - excludes all color from the image if set to false
4. progress - generates a progressive frame with both fields being the first.
5. emph - applies a ~3MHz lowpass + HF emphasis filter that prevents cross-color
6. filt - applies a lowpass filter to the color signal to prevent dot crawl on 1D decoders
7. glob_sample - the starting sample for the frame. Can be always set to zero but for extra color stability put this

If that is not enough you can individually use gen_field1 and gen_field2.

## Screenshots/Videos

### NTSC full frame and video example
![Frame](examples/frame_ntsc_source_ar43_1_ntsc2.png)  
<img width="720" height="480" alt="ezgif-19e494ceb11ce644" src="https://github.com/user-attachments/assets/944a58bc-9369-417e-80ba-3c3906efb088" />

### PAL full frame and video example
![Frame](examples/frame_pal_source_ar43_1_pal2.png)  
<img width="720" height="576" alt="ezgif-1353e1ff719a1777" src="https://github.com/user-attachments/assets/252796f6-fe87-4482-9089-397bab363b9d" />
