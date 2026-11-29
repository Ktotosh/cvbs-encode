import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, lfilter

IS_PAL = False
IS_SECAM = False

F_SC = 0
FS = 0
TARGET_FPS = 0.0
LINE_DURATION = 0.0
SP_PER_LINE = 0.0
ACTIVE_US = 0.0
ACTIVE_SP = 0
HBI_SP = 0
SYNC_PULSE_SP = 0
PRE_BRST_SP = 0
BRST_CYCLES = 0
BRST_SP = 0
BACK_PORCH_SP = 0
POST_BRST_SP = 0
PREEQ_PULSE_SP = 0
PREEQ_BLANK_SP = 0
VSYNC_PULSE_SP = 0
VSYNC_SERR_SP = 0
HALF_LINE_SP = 0
HLINE_FPRSP = 0
HLINE_VISSP = 0
BLUR_SIZE_SP = 0
FRAME_HEIGHT = 0
ACT_LINES_FIELD = 0
IRE_WHITE = 0
IRE_BLACK = 0
IRE_BLANK = 0
IRE_SYNC = 0
CHROMA_SCALE = 0.0

SECAM_FM_FREQ = 4328125.0
SECAM_CB_FREQ = 4250000.0
SECAM_CR_FREQ = 4406250.0
SECAM_BELL_F0 = 4286000.0

SECAM_BURST_START = 0
SECAM_BURST_END = 0
SECAM_BURST_WIN = None
SECAM_LUMA_B = None
SECAM_LUMA_A = None
SECAM_CHROMA_B = None
SECAM_CHROMA_A = None
SECAM_IIR_B = None
SECAM_IIR_A = None


def set_video_system(pal=False, secam=False):
    global IS_PAL, IS_SECAM, F_SC, FS, TARGET_FPS, LINE_DURATION, SP_PER_LINE
    global ACTIVE_US, ACTIVE_SP, HBI_SP
    global SYNC_PULSE_SP, PRE_BRST_SP, BRST_CYCLES, BRST_SP, POST_BRST_SP, BACK_PORCH_SP
    global PREEQ_PULSE_SP, PREEQ_BLANK_SP, VSYNC_PULSE_SP, VSYNC_SERR_SP
    global HALF_LINE_SP, HLINE_FPRSP, HLINE_VISSP
    global BLUR_SIZE_SP, FRAME_HEIGHT, ACT_LINES_FIELD
    global IRE_WHITE, IRE_BLACK, IRE_BLANK, IRE_SYNC, CHROMA_SCALE
    global SECAM_BURST_START, SECAM_BURST_END, SECAM_BURST_WIN
    global SECAM_LUMA_B, SECAM_LUMA_A, SECAM_CHROMA_B, SECAM_CHROMA_A, SECAM_IIR_B, SECAM_IIR_A

    if isinstance(pal, str):
        mode = pal.strip().lower()
        secam = (mode == "secam")
        pal = (mode == "pal")

    if secam:
        IS_SECAM = True
        IS_PAL = False
    elif pal:
        IS_PAL = True
        IS_SECAM = False
    else:
        IS_PAL = False
        IS_SECAM = False

    if IS_PAL or IS_SECAM:
        IRE_WHITE = int(round(127 + (0.7 * 128)))
        IRE_BLACK = 127
        IRE_BLANK = 127
        IRE_SYNC = int(round(127 - (0.3 * 128)))
        CHROMA_SCALE = 0.47 * (IRE_WHITE - IRE_BLACK)
        F_SC = SECAM_FM_FREQ if IS_SECAM else 4433618.75
        FS = 14375000.0
        TARGET_FPS = 25.0
        LINE_DURATION = 64e-6
        SP_PER_LINE = 920.0
        ACTIVE_US = 52.0e-6
        ACTIVE_SP = round(FS * ACTIVE_US)
        HBI_SP = SP_PER_LINE - ACTIVE_SP
        SYNC_PULSE_SP = round(4.7e-6 * FS)
        PRE_BRST_SP = round(0.9e-6 * FS)
        BRST_CYCLES = 9
        BRST_SP = round(FS / F_SC * BRST_CYCLES)
        BACK_PORCH_SP = round(5.6e-6 * FS)
        POST_BRST_SP = BACK_PORCH_SP - PRE_BRST_SP - BRST_SP
        PREEQ_PULSE_SP = round(2.35e-6 * FS)
        PREEQ_BLANK_SP = (SP_PER_LINE - 2 * PREEQ_PULSE_SP) // 2
        VSYNC_PULSE_SP = round(27.3e-6 * FS)
        VSYNC_SERR_SP = round(4.7e-6 * FS)
        HALF_LINE_SP = SP_PER_LINE // 2
        HLINE_FPRSP = round(5.0e-6 * FS)
        HLINE_VISSP = HALF_LINE_SP - HLINE_FPRSP
        BLUR_SIZE_SP = int(ACTIVE_SP / 66)
        FRAME_HEIGHT = 576
        ACT_LINES_FIELD = 288

        if IS_SECAM:
            rise_sp = max(2, round(1.0e-6 * FS))
            half_rise = rise_sp // 2
            SECAM_BURST_START = max(SYNC_PULSE_SP, SYNC_PULSE_SP + PRE_BRST_SP - half_rise)
            SECAM_BURST_END = min(int(SP_PER_LINE), SYNC_PULSE_SP + BACK_PORCH_SP + ACTIVE_SP + half_rise)

            win_len = SECAM_BURST_END - SECAM_BURST_START
            SECAM_BURST_WIN = np.ones(win_len, dtype=np.float64)
            rise_env = 0.5 * (1.0 - np.cos(np.pi * np.arange(rise_sp) / rise_sp))
            fall_env = 0.5 * (1.0 + np.cos(np.pi * np.arange(rise_sp) / rise_sp))
            SECAM_BURST_WIN[:rise_sp] = rise_env
            SECAM_BURST_WIN[-rise_sp:] = fall_env

            b_bs, a_bs = butter(2, [SECAM_FM_FREQ - 1.0e6, SECAM_FM_FREQ + 1.0e6], btype='bandstop', fs=FS)
            SECAM_LUMA_B = ((2.0 * b_bs + a_bs) / 3.0).astype(np.float64)
            SECAM_LUMA_A = a_bs.astype(np.float64)

            b_ch, a_ch = butter(4, 1.70e6, btype='low', fs=FS)
            SECAM_CHROMA_B = b_ch.astype(np.float64)
            SECAM_CHROMA_A = a_ch.astype(np.float64)

            w1 = np.tan(np.pi * 85.0e3 / FS)
            w2 = np.tan(np.pi * 255.0e3 / FS)
            gain_ratio = w2 / w1
            SECAM_IIR_B = np.array([
                gain_ratio * (1.0 + w1) / (1.0 + w2),
                gain_ratio * (w1 - 1.0) / (1.0 + w2),
            ], dtype=np.float64)
            SECAM_IIR_A = np.array([
                1.0,
                (w2 - 1.0) / (1.0 + w2),
            ], dtype=np.float64)
        else:
            SECAM_BURST_WIN = None
            SECAM_LUMA_B = None
            SECAM_LUMA_A = None
            SECAM_CHROMA_B = None
            SECAM_CHROMA_A = None
            SECAM_IIR_B = None
            SECAM_IIR_A = None
    else:
        IRE_WHITE = int(round(127 + (0.714 * 128)))
        IRE_BLACK = int(round(127 + (0.054 * 128)))
        IRE_BLANK = 127
        IRE_SYNC = int(round(127 - (0.286 * 128)))
        CHROMA_SCALE = 0.47 * (IRE_WHITE - IRE_BLACK)
        F_SC = 3579545
        FS = F_SC * 4.0
        TARGET_FPS = 30000.0 / 1001.0
        LINE_DURATION = 63.555555e-6
        SP_PER_LINE = 910.0
        ACTIVE_US = 52.6e-6
        ACTIVE_SP = round(FS * ACTIVE_US)
        HBI_SP = SP_PER_LINE - ACTIVE_SP
        SYNC_PULSE_SP = 67
        PRE_BRST_SP = 8
        BRST_CYCLES = 9
        BRST_SP = round(FS / F_SC * BRST_CYCLES)
        POST_BRST_SP = SYNC_PULSE_SP - PRE_BRST_SP - BRST_SP
        BACK_PORCH_SP = PRE_BRST_SP + BRST_SP + POST_BRST_SP
        PREEQ_PULSE_SP = round(2.3e-6 * FS)
        PREEQ_BLANK_SP = (SP_PER_LINE - 2 * PREEQ_PULSE_SP) // 2
        VSYNC_PULSE_SP = round(27.1e-6 * FS)
        VSYNC_SERR_SP = round(4.7e-6 * FS)
        HALF_LINE_SP = SP_PER_LINE // 2
        HLINE_FPRSP = 21
        HLINE_VISSP = HALF_LINE_SP - HLINE_FPRSP
        BLUR_SIZE_SP = int(ACTIVE_SP / 66)
        FRAME_HEIGHT = 480
        ACT_LINES_FIELD = 240
        SECAM_BURST_WIN = None
        SECAM_LUMA_B = None
        SECAM_LUMA_A = None
        SECAM_CHROMA_B = None
        SECAM_CHROMA_A = None
        SECAM_IIR_B = None
        SECAM_IIR_A = None


def convert_color(frame_array, logo_img=None):
    img = Image.fromarray(np.uint8(frame_array)).convert('RGB')
    img = img.resize((720, FRAME_HEIGHT))
    if logo_img is not None:
        img.paste(logo_img, (0, 0))
    arr = np.array(img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    Y = 0.299 * r + 0.587 * g + 0.114 * b
    Y = np.clip(Y, 0, 255)
    if IS_PAL:
        U = 0.492111 * (b - Y)
        V = 0.877283 * (r - Y)
        U = np.clip(U, -113, 113)
        V = np.clip(V, -157, 157)
        return Y, U, V
    elif IS_SECAM:
        Db = 1.505 * ((b - Y) / 255.0)
        Dr = -1.902 * ((r - Y) / 255.0)
        return Y, Db, Dr
    else:
        I = 0.596 * r - 0.275 * g - 0.321 * b
        Q = 0.212 * r - 0.523 * g + 0.311 * b
        I = np.clip(I, -152, 152)
        Q = np.clip(Q, -134, 134)
        return Y, I, Q


def apply_emph(y_line, strength=0.5, N_samples=4):
    y_line = np.array(y_line, dtype=float)
    window = np.ones(N_samples) / N_samples
    y_line_smoothed = np.convolve(y_line, window, mode='same')
    gradient = np.diff(y_line_smoothed, prepend=y_line_smoothed[0])
    mask = gradient > 0
    emphasized_y = y_line_smoothed.copy()
    emphasized_y[mask] += gradient[mask] * strength
    emphasized_y = np.clip(emphasized_y, 0, 255)
    return emphasized_y


def bell_filter(freq):
    f = freq / SECAM_BELL_F0 - SECAM_BELL_F0 / freq
    lq = 16.0 * f
    rq = 1.26 * f
    d = 1.0 + rq * rq
    g_re = 0.115 * (1.0 + lq * rq) / d
    g_im = 0.115 * (lq - rq) / d
    return g_re, g_im


def gen_pulse(samples, level):
    return np.full(int(samples), float(level), dtype=np.float32)


def gen_cbrst(glob_sample, cycles=None, phase_mult=1.0, c_dev=None, abs_line=None):
    if IS_SECAM:
        if abs_line is None:
            abs_line = int(round(glob_sample / SP_PER_LINE))
            is_dr = (phase_mult > 0) if phase_mult != 1.0 else (abs_line % 2 == 1)
        else:
            is_dr = (abs_line % 2 == 1)

        if c_dev is None:
            freq = np.full(len(SECAM_BURST_WIN), SECAM_CR_FREQ if is_dr else SECAM_CB_FREQ, dtype=np.float64)
        else:
            if is_dr:
                freq = np.clip(SECAM_CR_FREQ + c_dev, SECAM_CR_FREQ - 506.0e3, SECAM_CR_FREQ + 350.0e3)
            else:
                freq = np.clip(SECAM_CB_FREQ + c_dev, SECAM_CB_FREQ - 350.0e3, SECAM_CB_FREQ + 506.0e3)

        phase_0 = 0.0 if (abs_line % 3 == 0) else np.pi
        phi = phase_0 + np.cumsum(2.0 * np.pi * freq / FS)

        g_re, g_im = bell_filter(freq)
        burst = (g_re * np.cos(phi) - g_im * np.sin(phi)) * (IRE_WHITE - IRE_BLACK) * SECAM_BURST_WIN
        return burst.astype(np.float32)

    if cycles is None:
        cycles = BRST_CYCLES
    t = (glob_sample + np.arange(BRST_SP)) / FS
    if IS_PAL:
        burst_angle = np.deg2rad(75) if phase_mult > 0 else np.deg2rad(-135.0)
        burst = np.sin(2 * np.pi * F_SC * t + burst_angle)
        burst *= 0.25 * (IRE_WHITE - IRE_BLACK)
    else:
        burst = np.sin(2 * np.pi * F_SC * t + np.pi - np.deg2rad(30))
        burst *= 0.2 * (IRE_WHITE - IRE_BLACK)

    burst += IRE_BLANK
    return burst.astype(np.float32)


def gen_vline(y_line, c1_line, c2_line, glob_sample, sat_threshold=150.0, carrier_amp=None, linecolor=True, iqfilter=False, line_idx=0, field_idx=0):
    current_start = int(round(glob_sample))
    exact_next_global = glob_sample + SP_PER_LINE
    target_len = int(round(exact_next_global)) - current_start

    if y_line is None:
        y_interp = np.full(ACTIVE_SP, IRE_BLACK, dtype=np.float32)
    else:
        scale = (IRE_WHITE - IRE_BLACK) / 255.0
        y_interp_vals = np.interp(np.linspace(0, len(y_line) - 1, ACTIVE_SP), np.arange(len(y_line)), y_line)
        y_interp = (IRE_BLACK + y_interp_vals * scale).astype(np.float32)

    if IS_SECAM:
        sync = gen_pulse(SYNC_PULSE_SP, IRE_SYNC)
        back_porch = gen_pulse(BACK_PORCH_SP, IRE_BLANK)

        if linecolor and c1_line is not None and c2_line is not None:
            y_filtered = lfilter(SECAM_LUMA_B, SECAM_LUMA_A, y_interp.astype(np.float64) - IRE_BLACK) + IRE_BLACK
            y_interp = y_filtered.astype(np.float32)

            abs_line = int(round(glob_sample / SP_PER_LINE)) + field_idx
            is_dr = (abs_line % 2 == 1)

            c_line = c2_line if is_dr else c1_line
            c_active = np.interp(
                np.linspace(0, len(c_line) - 1, ACTIVE_SP),
                np.arange(len(c_line)),
                c_line
            ).astype(np.float64)

            if iqfilter and BLUR_SIZE_SP > 1:
                c_active = uniform_filter1d(c_active, size=BLUR_SIZE_SP)

            win_len = SECAM_BURST_END - SECAM_BURST_START
            c_dev = np.zeros(win_len, dtype=np.float64)
            act_start_inwin = (SYNC_PULSE_SP + BACK_PORCH_SP) - SECAM_BURST_START
            act_end_inwin = min(win_len, act_start_inwin + ACTIVE_SP)
            copy_len = act_end_inwin - act_start_inwin

            nominal_dev = 280.0e3 if is_dr else 230.0e3
            c_dev[act_start_inwin:act_end_inwin] = c_active[:copy_len] * nominal_dev

            c_dev = lfilter(SECAM_CHROMA_B, SECAM_CHROMA_A, c_dev)
            c_dev = lfilter(SECAM_IIR_B, SECAM_IIR_A, c_dev)

            subcarrier = gen_cbrst(glob_sample, c_dev=c_dev, abs_line=abs_line)

            line = np.concatenate([sync, back_porch, y_interp]).astype(np.float32)
            if len(line) < target_len:
                padding = gen_pulse(target_len - len(line), IRE_BLANK)
                line = np.concatenate([line, padding]).astype(np.float32)
            else:
                line = line[:target_len].astype(np.float32)

            end_idx = min(SECAM_BURST_END, len(line))
            line[SECAM_BURST_START:end_idx] += subcarrier[:end_idx - SECAM_BURST_START]
            line = np.clip(line, 0.0, 255.0).astype(np.float32)
            return line, exact_next_global
        else:
            active = np.clip(y_interp, 0.0, 255.0).astype(np.float32)
            line = np.concatenate([sync, back_porch, active]).astype(np.float32)
            if len(line) < target_len:
                padding = gen_pulse(target_len - len(line), IRE_BLANK)
                line = np.concatenate([line, padding]).astype(np.float32)
            else:
                line = line[:target_len].astype(np.float32)
            return line, exact_next_global

    phase_mult = -1.0 if (IS_PAL and (line_idx % 2 == 1)) else 1.0

    if not linecolor or c1_line is None or c2_line is None:
        chroma = np.zeros(ACTIVE_SP, dtype=np.float32)
    else:
        c1_interp = np.interp(np.linspace(0, len(c1_line) - 1, ACTIVE_SP), np.arange(len(c1_line)), c1_line).astype(np.float32)
        c2_interp = np.interp(np.linspace(0, len(c2_line) - 1, ACTIVE_SP), np.arange(len(c2_line)), c2_line).astype(np.float32)
        if iqfilter and BLUR_SIZE_SP > 1:
            c1_interp = uniform_filter1d(c1_interp, size=BLUR_SIZE_SP)
            c2_interp = uniform_filter1d(c2_interp, size=BLUR_SIZE_SP)
        if IS_PAL:
            c1_norm = c1_interp / 113
            c2_norm = c2_interp / 157
        else:
            c1_norm = c1_interp / 152
            c2_norm = c2_interp / 134
        t = (glob_sample + np.arange(ACTIVE_SP)) / FS
        angle = 2.0 * np.pi * F_SC * t
        if IS_PAL:
            chroma_signal = -(c1_norm * np.sin(angle) + (c2_norm * phase_mult) * np.cos(angle)) * CHROMA_SCALE
        else:
            chroma_signal = -(c1_norm * np.cos(angle) + c2_norm * np.sin(angle)) * CHROMA_SCALE

        chroma_mag = np.sqrt(c1_interp**2 + c2_interp**2)
        if carrier_amp is None:
            carrier_amp = 0.2 * (IRE_WHITE - IRE_BLACK)
        carrier = np.sin(angle + np.pi) * carrier_amp
        mask = chroma_mag > sat_threshold
        chroma = chroma_signal.astype(np.float32)

    sync = gen_pulse(SYNC_PULSE_SP, IRE_SYNC)
    pre_burst = gen_pulse(PRE_BRST_SP, IRE_BLANK)

    if linecolor:
        burst = gen_cbrst(glob_sample + len(sync) + len(pre_burst), phase_mult=phase_mult)
    else:
        burst = np.zeros(BRST_SP, dtype=np.float32)

    post_burst = gen_pulse(POST_BRST_SP, IRE_BLANK)
    back_porch = np.concatenate([pre_burst, burst, post_burst])
    active = y_interp + chroma
    active = np.clip(active, 0.0, 255.0).astype(np.float32)
    line = np.concatenate([sync, back_porch, active]).astype(np.float32)
    if len(line) < target_len:
        padding = gen_pulse(target_len - len(line), IRE_BLANK)
        line = np.concatenate([line, padding]).astype(np.float32)
    else:
        line = line[:target_len].astype(np.float32)
    return line, exact_next_global


def gen_eqpulse(glob_sample):
    current_start = int(round(glob_sample))
    exact_next_global = glob_sample + HALF_LINE_SP
    target_len = int(round(exact_next_global)) - current_start
    pulse = gen_pulse(PREEQ_PULSE_SP, IRE_SYNC)
    blank = gen_pulse(target_len - PREEQ_PULSE_SP, IRE_BLANK)
    line = np.concatenate([pulse, blank]).astype(np.float32)
    return line, exact_next_global


def gen_vpulse(glob_sample):
    out = []
    exact_global = glob_sample
    count = 5 if (IS_PAL or IS_SECAM) else 6
    for _ in range(count):
        current_start = int(round(exact_global))
        exact_next_global = exact_global + HALF_LINE_SP
        target_len = int(round(exact_next_global)) - current_start
        pulse = gen_pulse(VSYNC_PULSE_SP, IRE_SYNC)
        serration = gen_pulse(VSYNC_SERR_SP, IRE_BLANK)
        base_line = np.concatenate([pulse, serration])
        if len(base_line) < target_len:
            padding = gen_pulse(target_len - len(base_line), IRE_BLANK)
            line = np.concatenate([base_line, padding])
        else:
            line = base_line[:target_len]
        out.append(line.astype(np.float32))
        exact_global = exact_next_global

    return np.concatenate(out), exact_global


def gen_hline1(glob_sample):
    current_start = int(round(glob_sample))
    exact_next_global = glob_sample + HALF_LINE_SP
    target_len = int(round(exact_next_global)) - current_start
    sync_pulse = gen_pulse(SYNC_PULSE_SP, IRE_SYNC)
    back_porch = gen_pulse(BACK_PORCH_SP, IRE_BLANK)
    remaining_samples = target_len - len(sync_pulse) - len(back_porch)
    if remaining_samples > 0:
        active_part = gen_pulse(remaining_samples, IRE_BLACK)
        line = np.concatenate([sync_pulse, back_porch, active_part])
    else:
        line = np.concatenate([sync_pulse, back_porch])[:target_len]
    if len(line) < target_len:
        line = np.concatenate([line, gen_pulse(target_len - len(line), IRE_BLANK)])

    return line.astype(np.float32), exact_next_global


def gen_hline2(glob_sample):
    current_start = int(round(glob_sample))
    exact_next_global = glob_sample + HALF_LINE_SP
    target_len = int(round(exact_next_global)) - current_start
    visible_part = gen_pulse(HLINE_VISSP, IRE_BLACK)
    front_porch = gen_pulse(HLINE_FPRSP, IRE_BLANK)
    line = np.concatenate([visible_part, front_porch])
    if len(line) < target_len:
        line = np.concatenate([line, gen_pulse(target_len - len(line), IRE_BLANK)])
    else:
        line = line[:target_len]
    return line.astype(np.float32), exact_next_global


def gen_field1(Y, C1, C2, glob_sample, emphasize=True, filtere=False):
    field_lines = []
    if IS_PAL or IS_SECAM:
        # vsync pulses
        vsync, glob_sample = gen_vpulse(glob_sample)
        field_lines.append(vsync)
        # eq pulses
        for _ in range(5):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # 17 blank lines
        for _ in range(17):
            blank_y = np.full(720, 0, dtype=np.float32)
            line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
            field_lines.append(line)

        prev_db = None
        prev_dr = None

        # active video
        for i in range(ACT_LINES_FIELD):
            line_num = i * 2 + 1
            if line_num < Y.shape[0]:
                pixels_y = Y[line_num]
                if emphasize:
                    pixels_y = apply_emph(pixels_y, strength=1.5)
                pixels_c1 = C1[line_num] if C1 is not None else None
                pixels_c2 = C2[line_num] if C2 is not None else None

                if IS_SECAM and pixels_c1 is not None and pixels_c2 is not None:
                    abs_line = int(round(glob_sample / SP_PER_LINE))
                    is_dr = (abs_line % 2 == 1)
                    if prev_db is None:
                        prev_db = pixels_c1
                        prev_dr = pixels_c2
                    if is_dr:
                        tx_c1 = pixels_c1
                        tx_c2 = 0.5 * (pixels_c2 + prev_dr)
                        prev_db = pixels_c1
                    else:
                        tx_c1 = 0.5 * (pixels_c1 + prev_db)
                        tx_c2 = pixels_c2
                        prev_dr = pixels_c2
                else:
                    tx_c1, tx_c2 = pixels_c1, pixels_c2

                line, glob_sample = gen_vline(
                    pixels_y, tx_c1, tx_c2, glob_sample,
                    iqfilter=filtere, line_idx=i, field_idx=0
                )
                field_lines.append(line)
            else:
                blank_y = np.full(720, 0, dtype=np.float32)
                line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
                field_lines.append(line)
        # 5 more eq pulses
        for _ in range(5):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)

    else:
        # eq pulses
        for _ in range(6):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # vsync pulses
        vsync, glob_sample = gen_vpulse(glob_sample)
        field_lines.append(vsync)
        # more eq pulses
        for _ in range(6):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # blank lines
        for _ in range(13):
            blank_y = np.full(720, 0, dtype=np.float32)
            line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
            field_lines.append(line)
        # active video
        for i in range(ACT_LINES_FIELD):
            line_num = i * 2
            if line_num < Y.shape[0]:
                pixels_y = Y[line_num]
                if emphasize:
                    pixels_y = apply_emph(pixels_y, strength=1.5)
                pixels_c1 = C1[line_num] if C1 is not None else None
                pixels_c2 = C2[line_num] if C2 is not None else None
                line, glob_sample = gen_vline(
                    pixels_y, pixels_c1, pixels_c2, glob_sample,
                    iqfilter=filtere, line_idx=i
                )
                field_lines.append(line)
            else:
                blank_y = np.full(720, 0, dtype=np.float32)
                line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
                field_lines.append(line)
        # a half line at the end so its 262.5
        half_line, glob_sample = gen_hline1(glob_sample)
        field_lines.append(half_line)

    return np.concatenate(field_lines), glob_sample


def gen_field2(Y, C1, C2, glob_sample, emphasize=True, filtere=False):
    field_lines = []
    if IS_PAL or IS_SECAM:
        # vsync pulses
        vsync, glob_sample = gen_vpulse(glob_sample)
        field_lines.append(vsync)
        # eq pulses
        for _ in range(5):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # a half line
        half_line_sec, glob_sample = gen_hline2(glob_sample)
        field_lines.append(half_line_sec)
        # blank lines
        for _ in range(16):
            blank_y = np.full(720, 0, dtype=np.float32)
            line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False, field_idx=1)
            field_lines.append(line)

        prev_db = None
        prev_dr = None

        # active video
        for i in range(ACT_LINES_FIELD):
            line_num = i * 2
            if line_num < Y.shape[0]:
                pixels_y = Y[line_num]
                if emphasize:
                    pixels_y = apply_emph(pixels_y, strength=1.5)
                pixels_c1 = C1[line_num] if C1 is not None else None
                pixels_c2 = C2[line_num] if C2 is not None else None

                if IS_SECAM and pixels_c1 is not None and pixels_c2 is not None:
                    abs_line = int(round(glob_sample / SP_PER_LINE)) + 1
                    is_dr = (abs_line % 2 == 1)
                    if prev_db is None:
                        prev_db = pixels_c1
                        prev_dr = pixels_c2
                    if is_dr:
                        tx_c1 = pixels_c1
                        tx_c2 = 0.5 * (pixels_c2 + prev_dr)
                        prev_db = pixels_c1
                    else:
                        tx_c1 = 0.5 * (pixels_c1 + prev_db)
                        tx_c2 = pixels_c2
                        prev_dr = pixels_c2
                else:
                    tx_c1, tx_c2 = pixels_c1, pixels_c2

                line, glob_sample = gen_vline(
                    pixels_y, tx_c1, tx_c2, glob_sample,
                    iqfilter=filtere, line_idx=i, field_idx=1
                )
                field_lines.append(line)
            else:
                blank_y = np.full(720, 0, dtype=np.float32)
                line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False, field_idx=1)
                field_lines.append(line)
        # a half line
        half_line, glob_sample = gen_hline1(glob_sample)
        field_lines.append(half_line)
        # eq pulses
        for _ in range(5):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)

    else:
        # eq pulses
        for _ in range(6):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # vsync pulses
        vsync, glob_sample = gen_vpulse(glob_sample)
        field_lines.append(vsync)
        # eq pulses
        for _ in range(6):
            line, glob_sample = gen_eqpulse(glob_sample)
            field_lines.append(line)
        # a half line
        half_line_sec, glob_sample = gen_hline2(glob_sample)
        field_lines.append(half_line_sec)
        # blank lines
        for _ in range(13):
            blank_y = np.full(720, 0, dtype=np.float32)
            line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
            field_lines.append(line)
        # active video
        for i in range(ACT_LINES_FIELD):
            line_num = i * 2 + 1
            if line_num < Y.shape[0]:
                pixels_y = Y[line_num]
                if emphasize:
                    pixels_y = apply_emph(pixels_y, strength=1.5)
                pixels_c1 = C1[line_num] if C1 is not None else None
                pixels_c2 = C2[line_num] if C2 is not None else None
                line, glob_sample = gen_vline(
                    pixels_y, pixels_c1, pixels_c2, glob_sample,
                    iqfilter=filtere, line_idx=i
                )
                field_lines.append(line)
            else:
                blank_y = np.full(720, 0, dtype=np.float32)
                line, glob_sample = gen_vline(blank_y, None, None, glob_sample, False)
                field_lines.append(line)

    return np.concatenate(field_lines), glob_sample


def gen_frame(frame_rgb, logo_img=None, color=True, progress=False, emph=True, filt=False, glob_sample=0):
    if color:
        Y, C1, C2 = convert_color(frame_rgb, logo_img)
    else:
        Y, _, _ = convert_color(frame_rgb, logo_img)
        C1, C2 = None, None

    field_one, glob_sample = gen_field1(Y, C1, C2, glob_sample, emph, filt)

    if progress:
        cvbs_signal = np.tile(field_one, 2)
        glob_sample += len(field_one)
    else:
        field_two, glob_sample = gen_field2(Y, C1, C2, glob_sample, emph, filt)
        cvbs_signal = np.concatenate([field_one, field_two])

    return cvbs_signal, glob_sample
