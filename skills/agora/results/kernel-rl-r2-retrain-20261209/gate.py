"""gate.py <train.log>: exit 0 when the policy stayed on its data, the held-out eval's precondition.

Steady means the mean log-prob of the passing replies over every window of 5 steps is at least -0.8, and no step's
grad norm exceeds 0.5. Round 1 held -0.62 to -0.44 and 0.18; the drifted round 2 reached -1.31 and 3.31. A gate on
the last 5 steps alone passed prob_weighted at 2e-5, which dipped to -1.01 mid-run and then refused 116 of 148
held-out attempts."""
import ast, re, sys
txt = open(sys.argv[1], errors="replace").read().replace("\r", "\n")
steps = []
for m in re.finditer(r"\{'loss'.*?\}", txt):
    try: steps.append(ast.literal_eval(m.group(0)))
    except (ValueError, SyntaxError): pass
if not steps:
    sys.exit("no logged step")
lp = [float(s["positive/logps_mean"]) for s in steps]
pos = min(sum(lp[i:i + 5]) / len(lp[i:i + 5]) for i in range(max(1, len(lp) - 4)))
gmax = max(float(s["grad_norm"]) for s in steps)
print(f"steps {len(steps)} passing log-prob, lowest 5-step mean {pos:.3f} max grad norm {gmax:.3f}")
sys.exit(0 if pos >= -0.8 and gmax <= 0.5 else 1)
