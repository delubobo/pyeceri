"""Minimal quickstart reproducing the Lan & Awolusi (2026) JSR Fig. 14 benchmark."""
from pyeceri import compute_eceri

result = compute_eceri(r0=7, h_m=10.0, s=1, theta_deg=20.0, d_m=1.4)

print(f"Contextual amplification Phi : {result.phi_pct:.4f}% (published: 13.9%)")
print(f"ECERI risk score             : {result.r_eceri:.4f} (rounded 1-dp: {result.r_eceri_rounded_1dp:.1f})")
print(f"Action band transition       : {result.reba_band} -> {result.eceri_band}")
print(f"Dominant physical driver     : {result.dominant_factor}")
print(f"Table 9 priority             : {result.control_priority}")
print(f"Table 9 targeted control     : {result.recommended_control}")
