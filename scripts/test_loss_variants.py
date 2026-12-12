import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import loss_variants as lv
from ultralytics.utils.loss import BboxLoss

torch.manual_seed(0)
b, a, nc, reg = 2, 50, 4, 16
pd = torch.randn(b, a, 4 * reg, requires_grad=True)
cx = torch.rand(b, a, 1) * 20 + 10; cy = torch.rand(b, a, 1) * 20 + 10
w = torch.rand(b, a, 1) * 8 + 1; h = torch.rand(b, a, 1) * 8 + 1
tb = torch.cat([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
pb = tb + torch.randn_like(tb) * 0.5
ap = torch.rand(a, 2) * 30
ts = torch.rand(b, a, nc) * (torch.rand(b, a, 1) > 0.5)
fg = ts.sum(-1) > 0
sm = ts.sum().clamp(min=1)
args = (pd, pb, ap, tb, ts, sm, fg, torch.tensor([416., 416.]), torch.ones(a, 1))
bl = BboxLoss(reg)
ref = bl(*args)
lv.enable_geometry(True)
# 1) unit weights reproduce original: temporarily force g==1
lo, hi = lv.GEO_LO, lv.GEO_HI; lv.GEO_LO = lv.GEO_HI = 1.0
unit = bl(*args); lv.GEO_LO, lv.GEO_HI = lo, hi
assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(ref, unit)), 'unit weights != original'
# 2) active geometry: finite loss/grad, differs from original
out = bl(*args); (out[0] + out[1]).backward()
assert all(torch.isfinite(o) for o in out) and torch.isfinite(pd.grad).all()
assert not torch.allclose(ref[0], out[0])
# 3) no foreground (background-only batch)
empty = (pd.detach().requires_grad_(), pb, ap, tb, torch.zeros_like(ts), torch.tensor(1.), torch.zeros_like(fg), *args[7:])
e = bl(*empty); assert all(torch.isfinite(o) and o == 0 for o in e)
# 4) factor bounds / elongated boxes get larger g
f = lv.geo_factor(torch.tensor([[0, 0, 10, 10.], [0, 0, 40, 4.], [0, 0, 100, 1.]]))
print('g for AR 1, 10, 100:', f.flatten().tolist()); assert f[0] < f[1] <= f[2] <= lv.GEO_HI
lv.enable_geometry(False)
assert torch.allclose(bl(*args)[0], ref[0])
print('ALL TESTS PASSED', [float(x) for x in ref], [float(x) for x in out])
