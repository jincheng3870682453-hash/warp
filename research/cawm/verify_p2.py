"""Minimal numeric check for the K=2 P2 analysis (group-lasso action Jacobian under rotations)."""
import numpy as np

th = np.linspace(0, 2 * np.pi, 200001)
for b1, b2 in [(1.0, 2.0), (1.0, 1.0), (2.0, 0.5)]:
    om = np.sqrt(b1**2 * np.cos(th)**2 + b2**2 * np.sin(th)**2) + np.sqrt(b1**2 * np.sin(th)**2 + b2**2 * np.cos(th)**2)
    i_min = int(np.argmin(om)); i_max = int(np.argmax(om))
    print(f"b=({b1},{b2}): min={om[i_min]:.6f} at theta={th[i_min]:.4f} rad; max={om[i_max]:.6f}; variance over circle={np.var(om):.3e}; |b1|+|b2|={abs(b1)+abs(b2):.6f}")
