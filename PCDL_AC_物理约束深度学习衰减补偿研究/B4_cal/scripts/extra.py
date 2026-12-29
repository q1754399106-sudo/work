from cal import *
for src in ['-3','0','3']:fit(src,'KJ',w=1)
for k in ['Wang','Legacy']:fit('G',k,w=1)
for v in [-2.,2.]:fit('G','KJ',init=v)
for k in ['Legacy','Wang']:fit('G',k,'fixed')
