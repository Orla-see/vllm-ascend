SHARED = (0, 24, "out")
PRIMARY = "reject_reset"
VERIFY = {m:(*SHARED, m) for m in (PRIMARY, "short", "adj2", "near")}
VERIFY.update(exact=(0,0), prior=(0,32,"up"))
