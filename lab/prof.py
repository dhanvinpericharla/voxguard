import sys, time

sys.path.insert(0, "/voxguard/lab")
import torch, tune, ear3, torch.nn.functional as F

torch.set_num_threads(2)
e = ear3.load(8)
J = tune.Judge(e, 8)
o = torch.optim.AdamW(J.parameters(), lr=1e-5, fused=True)
X = torch.randn(16, 199, 1024) * 5
y = torch.randint(0, 2, (16,)).float()
for i in range(4):
    t = [time.time()]
    with torch.autocast("cpu", torch.bfloat16):
        z = J(X)
    L = F.binary_cross_entropy_with_logits(z, y)
    t.append(time.time())
    L.backward()
    t.append(time.time())
    torch.nn.utils.clip_grad_norm_(J.parameters(), 2.0)
    t.append(time.time())
    o.step()
    t.append(time.time())
    o.zero_grad(set_to_none=True)
    print(
        "forward %.2f backward %.2f clip %.2f step %.2f" % tuple(b - a for a, b in zip(t, t[1:])), flush=True
    )
from torch.profiler import profile

with profile() as p:
    with torch.autocast("cpu", torch.bfloat16):
        z = J(X)
    F.binary_cross_entropy_with_logits(z, y).backward()
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=16, max_name_column_width=40))
