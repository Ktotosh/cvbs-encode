import struct
import numpy as np
from numba import njit, int32, int16, uint8

INDEX_TABLE = np.array([-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8], dtype=np.int8)
STEP_TABLE = np.array([
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
    3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487,
    12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
], dtype=np.int32)

@njit(cache=True)
def enc_ima(pcm_samples, step_index, out_buffer, out_offset):
    predicted_sample = int32(pcm_samples[0])
    index = step_index
    out_buffer[out_offset] = predicted_sample & 0xFF
    out_buffer[out_offset + 1] = (predicted_sample >> 8) & 0xFF
    out_buffer[out_offset + 2] = uint8(index)
    out_buffer[out_offset + 3] = 0
    
    byte_pos = out_offset + 4
    is_high_nibble = False
    current_byte = uint8(0)
    
    for i in range(1, len(pcm_samples)):
        sample = int32(pcm_samples[i])
        step = STEP_TABLE[index]
        diff = sample - predicted_sample
        
        code = 0
        if diff < 0:
            code = 8
            diff = -diff
        
        if diff >= step:
            code |= 4
            diff -= step
        s = step >> 1
        if diff >= s:
            code |= 2
            diff -= s
        s >>= 1
        if diff >= s:
            code |= 1
            
        diff_q = step >> 3
        if code & 4: diff_q += step
        if code & 2: diff_q += (step >> 1)
        if code & 1: diff_q += (step >> 2)
        
        if code & 8: predicted_sample -= diff_q
        else: predicted_sample += diff_q
        
        if predicted_sample > 32767: predicted_sample = 32767
        elif predicted_sample < -32768: predicted_sample = -32768
        
        index += INDEX_TABLE[code & 7]
        if index < 0: index = 0
        elif index > 88: index = 88
        
        if not is_high_nibble:
            current_byte = uint8(code & 0x0F)
            is_high_nibble = True
        else:
            out_buffer[byte_pos] = (uint8(code) << 4) | current_byte
            byte_pos += 1
            is_high_nibble = False
            
    return index

class Writer:
    @classmethod
    def _create_wav_header(cls, data_size, sample_rate, num_channels, format_tag, bits_per_sample=16, total_samples=None):
        header = bytearray()
        is_adpcm = (format_tag == 17)
        fmt_size = 20 if is_adpcm else 16
        fact_size = 12 if is_adpcm else 0
        riff_size = 4 + (8 + fmt_size) + fact_size + (8 + data_size)

        header.extend(b'RIFF')
        header.extend(struct.pack('<I', riff_size))
        header.extend(b'WAVE')
        header.extend(b'fmt ')
        header.extend(struct.pack('<I', fmt_size))
        
        if is_adpcm:
            block_align = num_channels * 256 
            samples_in_block = (block_align - 4 * num_channels) * 2 // num_channels + 1
            byte_rate = (sample_rate * block_align) // samples_in_block
            header.extend(struct.pack('<HHIIHHH', format_tag, num_channels, 
                                      sample_rate, byte_rate, block_align, 4, 2))
            header.extend(struct.pack('<H', samples_in_block))
            header.extend(b'fact')
            header.extend(struct.pack('<II', 4, total_samples))
        else:
            block_align = num_channels * (bits_per_sample // 8)
            byte_rate = sample_rate * block_align
            header.extend(struct.pack('<HHIIHH', format_tag, num_channels, 
                                      sample_rate, byte_rate, block_align, bits_per_sample))

        header.extend(b'data')
        header.extend(struct.pack('<I', data_size))
        return header

    @classmethod
    def save_wav(cls, path, data, sample_rate, data_format):
        num_channels = 1

        if data.dtype == np.uint8:
            data_float = (data.astype(np.float32) - 128.0) / 128.0
        elif data.dtype in (np.float32, np.float64):
            data_float = data.astype(np.float32)
        else:
            data_float = data.astype(np.float32) / 32768.0

        if data_format == "ima":
            pcm_samples = np.clip(data_float * 32767, -32768, 32767).astype(np.int16)
            
            block_size = 256
            samples_per_block = (block_size - 4) * 2 + 1
            num_blocks = (len(pcm_samples) + samples_per_block - 1) // samples_per_block
            adpcm_buffer = np.zeros(num_blocks * block_size, dtype=np.uint8)
            
            step_index = 0
            for i in range(num_blocks):
                start_idx = i * samples_per_block
                end_idx = start_idx + samples_per_block
                chunk = pcm_samples[start_idx : end_idx]
                
                if len(chunk) < samples_per_block:
                    temp_chunk = np.zeros(samples_per_block, dtype=np.int16)
                    temp_chunk[:len(chunk)] = chunk
                    chunk = temp_chunk
                
                step_index = enc_ima(chunk, step_index, adpcm_buffer, i * block_size)
            
            header = cls._create_wav_header(len(adpcm_buffer), sample_rate, num_channels, 17, 
                                          bits_per_sample=4, total_samples=len(pcm_samples))
            raw_data = adpcm_buffer.tobytes()

        elif data_format == "int16":
            pcm16 = np.clip(data_float * 32767, -32768, 32767).astype(np.int16)
            raw_data = pcm16.tobytes()
            header = cls._create_wav_header(len(raw_data), sample_rate, num_channels, 1, bits_per_sample=16)

        elif data_format == "uint8":
            u8 = np.clip((data_float * 127) + 128, 0, 255).astype(np.uint8)
            raw_data = u8.tobytes()
            header = cls._create_wav_header(len(raw_data), sample_rate, num_channels, 1, bits_per_sample=8)

        elif data_format == "float32":
            raw_data = data_float.astype(np.float32).tobytes()
            header = cls._create_wav_header(len(raw_data), sample_rate, num_channels, 3, bits_per_sample=32)

        with open(path, 'wb') as f:
            f.write(header)
            f.write(raw_data)