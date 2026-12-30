import sys
from geoclip import GeoCLIP

gps, probs = GeoCLIP().predict(sys.argv[1], top_k=5)
for (lat, lon), p in zip(gps, probs):
    print(f"{p:.3f}  https://www.google.com/maps?q={lat:.6f},{lon:.6f}")
