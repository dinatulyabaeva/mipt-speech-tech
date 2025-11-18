import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.fftpack import dct
import matplotlib.pyplot as plt
from pystoi import stoi

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel):
    return 700 * (10**(mel / 2595) - 1)

def mel_filterbank(sr, n_fft, n_mels=40, fmin=0, fmax=None):
    if fmax is None:
        fmax = sr / 2

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbanks = np.zeros((n_mels, n_fft // 2 + 1))

    for i in range(1, n_mels + 1):
        left = bins[i - 1]
        center = bins[i]
        right = bins[i + 1]

        for j in range(left, center):
            fbanks[i - 1, j] = (j - left) / (center - left)
        for j in range(center, right):
            fbanks[i - 1, j] = (right - j) / (right - center)

    return fbanks

def mel_spectrogram(x, sr, n_fft=1024, hop=256, n_mels=40):
    f, t, Zxx = stft(x, sr, nperseg=n_fft, noverlap=n_fft-hop)
    S = np.abs(Zxx)

    fbanks = mel_filterbank(sr, n_fft, n_mels)
    mel_spec = fbanks @ S

    return mel_spec

def spectral_gate(x, sr, n_fft=1024, hop=256, noise_frames=10, alpha=1.5):
    f, t, Zxx = stft(x, sr, nperseg=n_fft, noverlap=n_fft-hop)
    S = np.abs(Zxx)
    phase = np.angle(Zxx)

    noise_profile = np.mean(S[:, :noise_frames], axis=1, keepdims=True)

    mask = S > alpha * noise_profile
    S_denoised = S * mask

    Zxx_denoised = S_denoised * np.exp(1j * phase)
    _, x_hat = istft(Zxx_denoised, sr, nperseg=n_fft, noverlap=n_fft-hop)

    return x_hat

def sdr(true, pred):
    noise = true - pred
    return 10 * np.log10(np.sum(true**2) / np.sum(noise**2))

def si_sdr(s, s_hat):
    s_target = (np.dot(s_hat, s) / np.dot(s, s)) * s
    e = s_hat - s_target
    return 10 * np.log10(np.sum(s_target**2) / np.sum(e**2))


if __name__ == "__main__":
    x_noisy, sr = sf.read("sample-15s.wav")
    if x_noisy.ndim == 2:
        x_noisy = x_noisy.mean(axis=1)

    mel_before = mel_spectrogram(x_noisy, sr)

    x_clean = spectral_gate(x_noisy, sr)

    mel_after = mel_spectrogram(x_clean, sr)

    SDR = sdr(x_noisy, x_clean)
    SI_SDR = si_sdr(x_noisy, x_clean)
    STOI_score = stoi(x_noisy, x_clean, sr)

    print("SDR:", SDR)
    print("SI-SDR:", SI_SDR)
    print("STOI:", STOI_score)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title("Mel BEFORE")
    plt.imshow(20*np.log10(mel_before+1e-6), aspect="auto", origin="lower")
    
    plt.subplot(1, 2, 2)
    plt.title("Mel AFTER")
    plt.imshow(20*np.log10(mel_after+1e-6), aspect="auto", origin="lower")
    plt.show()

    sf.write("sample-15s.wav", x_clean, sr)