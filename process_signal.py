import numpy as np
from scipy.signal import find_peaks, windows
import matplotlib.pyplot as plt

# DPT Zone 5 reference (periods in sec, accelerations in g)
DPT_REFERENCE = {
    "periods": np.array([0.01, 0.2, 0.5, 1.0, 2.0, 5.0, 6.0]),
    "accelerations": np.array([0.075, 0.220, 0.250, 0.223, 0.126, 0.067, 0.047])
}

def voltage_to_g(voltage, full_range_voltage=2.5, full_range_g=1.8):
    return (voltage / full_range_voltage) * full_range_g

def apply_hamming_window(signal):
    return signal * windows.hamming(len(signal))


def perform_fft(signal, sample_rate):
    signal = signal - np.mean(signal)
    N = len(signal)
    freqs = np.fft.rfftfreq(N, d=1/sample_rate)
    fft_result = np.fft.rfft(apply_hamming_window(signal))
    magnitude = np.abs(fft_result) / N
    return freqs, magnitude

def smooth_spectrum(magnitudes, factor=0.5):
    smoothed = magnitudes.copy()
    for i in range(1, len(magnitudes) - 1):
        smoothed[i] = factor * magnitudes[i] + (1 - factor) * (magnitudes[i - 1] + magnitudes[i + 1]) / 2
    return smoothed

def convert_to_period_domain(freqs, magnitudes, min_period=0.01, max_period=6.0):
    valid = freqs > 0
    periods = 1 / freqs[valid]
    mags = magnitudes[valid]
    combined = list(zip(periods, mags))
    combined = sorted(filter(lambda p: min_period <= p[0] <= max_period, combined), key=lambda x: x[0])
    periods, mags = zip(*combined) if combined else ([], [])
    return np.array(periods), np.array(mags)


def find_spectral_peaks(values, periods, min_height_ratio=0.3, distance=3, max_peaks=5):
    if len(values) == 0:
        return []

    height_threshold = max(values) * min_height_ratio
    peaks, _ = find_peaks(values, height=height_threshold, distance=distance)
    sorted_peaks = sorted(peaks, key=lambda i: values[i], reverse=True)
    return [{
        "period": periods[i],
        "value": values[i],
        "normalizedValue": values[i] / max(values)
    } for i in sorted_peaks[:max_peaks]]

def process_signal(signal, sample_rate=100, segment_size=600, overlap=0.75, smoothing_factor=0.6):
    step = int(segment_size * (1 - overlap))
    segments = [signal[i:i + segment_size] for i in range(0, len(signal) - segment_size + 1, step)]
    if not segments:
        return [], []

    accumulated = None
    for segment in segments:
        segment = segment - np.mean(segment)
        freqs, mags = perform_fft(segment, sample_rate)
        if accumulated is None:
            accumulated = np.zeros_like(mags)
        accumulated[:len(mags)] += mags

    averaged = accumulated / len(segments)
    smoothed = smooth_spectrum(averaged, smoothing_factor)

    # Convert to period domain
    periods, spec_vals = convert_to_period_domain(freqs, smoothed)
    return periods, spec_vals

def classify_peak_levels(peaks, reference_curve):
    """
    Classify peak severity based on ratio to DPT reference curve.
    """
    levels = []
    for peak in peaks:
        closest_idx = (np.abs(reference_curve["periods"] - peak["period"])).argmin()
        reference_val = reference_curve["accelerations"][closest_idx]
        ratio = peak["value"] / reference_val if reference_val > 0 else 0

        if ratio < 0.2:
            level = "🟢 ปลอดภัย (ต่ำกว่า 20%)"
        elif ratio < 0.4:
            level = "🟡 อ่อน (20–40%)"
        elif ratio < 0.75:
            level = "🟠 ปานกลาง (40–75%)"
        elif ratio < 1.0:
            level = "🔴 รุนแรง (75–100%)"
        elif ratio < 1.25:
            level = "🚨 เกิน DPT (100–125%)"
        else:
            level = "💥 อันตรายมาก (เกิน 125%)"

        levels.append({
            "period": peak["period"],
            "value": peak["value"],
            "reference": reference_val,
            "ratio": ratio,
            "level": level
        })

    return levels

def simulate_earthquake_signal(level_g=0.2, sample_rate=100, duration_sec=10, freq=2.0):
    """
    สร้างสัญญาณแผ่นดินไหวเทียมที่มี peak ความเร่งระดับ level_g
    """
    t = np.linspace(0, duration_sec, duration_sec * sample_rate)
    signal = level_g * np.sin(2 * np.pi * freq * t)  # sine wave 2Hz
    noise = np.random.normal(0, level_g * 0.05, len(t))
    return signal + noise

def process_acc_signal(signal, sample_rate):
    # Process
    g_signal = voltage_to_g(signal)
    periods, spec_vals = process_signal(g_signal, sample_rate)
    peaks = find_spectral_peaks(spec_vals, periods)

    classified_peaks = classify_peak_levels(peaks, DPT_REFERENCE)

    return classified_peaks
