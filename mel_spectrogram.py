import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel):
    return 700 * (10**(mel / 2595) - 1)

def create_mel_filterbank(n_fft, n_mels=128, sr=22050):
     fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
     min_mel = hz_to_mel(0)
     max_mel = hz_to_mel(sr / 2)
     mel_points = np.linspace(min_mel, max_mel, n_mels + 2)
     hz_points = mel_to_hz(mel_points)
     mel_filters = np.zeros((n_mels, n_fft // 2 + 1))
     for i in range(1, n_mels + 1):
        left = (fft_freqs - hz_points[i - 1]) / (hz_points[i] - hz_points[i - 1])
        right = (hz_points[i + 1] - fft_freqs) / (hz_points[i + 1] - hz_points[i])
        mel_filters[i - 1] = np.maximum(0, np.minimum(left, right))
     return mel_filters

def stft(signal, n_fft=2048, hop_length=512):
     pad_length = n_fft // 2
     signal = np.pad(signal, (pad_length, pad_length), mode='constant')
     frames = []
     for i in range(0, len(signal) - n_fft + 1, hop_length):
        frame = signal[i:i + n_fft]
        windowed = frame * np.hanning(n_fft)
        frames.append(windowed)
     frames = np.array(frames).T
     stft_matrix = np.fft.rfft(frames, axis=0)
     magnitude = np.abs(stft_matrix)
     return magnitude

def mel_spectrogram(y, sr, n_fft=2048, hop_length=512, n_mels=128):
    S = stft(y, n_fft=n_fft, hop_length=hop_length)
    mel_filters = create_mel_filterbank(n_fft, n_mels=n_mels, sr=sr)
    mel_spec = np.dot(mel_filters, S)
    return mel_spec

if __name__ == "__main__":
    audio_path = "sample-15s.wav"
    y, sr = sf.read(audio_path)
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    mel_spec = mel_spectrogram(y, sr, n_fft=2048, hop_length=512, n_mels=128)

    log_mel_spec = np.log10(mel_spec + 1e-9)
    plt.figure(figsize=(10, 4))
    plt.imshow(log_mel_spec, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    plt.xlabel('Time Frame')
    plt.ylabel('Mel Filter')
    plt.tight_layout()
    plt.savefig('mel_spectrogram.png')
    plt.show()
    