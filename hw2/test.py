import soundfile as sf

x, sr = sf.read("sample-15s.wav")
print(sr, x.shape, x[:10])