"""Round 5 task A: training curves from r5_train*.log -> compact tables (hc64 / heldout plan S=1 metrics)."""
import re, sys
files = sys.argv[1:] or ["r5_train.log", "r5_train_p2.log", "r5_train_p3.log"]
pat = re.compile(r"\[(q90\+8|q90|exact)\] exact ([\d.]+) ref ([\d.]+) \(fc (\d+) fr (\d+)\) names ([\d.]+) ncalls ([\d.]+) par ([\d.]+) struct ([\d.]+) L\* ([\d.]+) pos ([\d.]+)")
for fn in files:
    print(f"## {fn}")
    for line in open(fn):
        m = re.search(r"(dev|heldout) step (\d+)(?: \(final\))? (dev64|hc64|heldout_clean|heldout_fresh)", line)
        if not m:
            m2 = re.search(r"step (\d+)/\d+ loss ([\d.]+).*?len-acc ([\d.]+) len-cov@.9 ([\d.]+)", line)
            if m2 and int(m2.group(1)) % 500 == 0:
                print(f"train step {m2.group(1)} loss {m2.group(2)} len-acc {m2.group(3)} cov {m2.group(4)}")
            continue
        _, step, sname = m.groups()
        if sname == "dev64" and "q90]" not in line and int(step) % 1000:
            pass
        sl = re.search(r"len argmax ([\d.]+) cov@.9 ([\d.]+) \| value-slot exact ([\d.]+)", line)
        head = f"{sname:13s} s{step:>5s} " + (f"len-argmax {sl.group(1)} cov {sl.group(2)} slot {sl.group(3)} " if sl else "")
        print(head + " ".join(f"[{g[0]}] ex {g[1]} ref {g[2]} fc/fr {g[3]}/{g[4]} nm {g[5]} nc {g[6]} par {g[7]} st {g[8]} L* {g[9]} pos {g[10]}"
                              for g in pat.findall(line)))
