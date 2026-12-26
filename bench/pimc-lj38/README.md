# LJ38 path-integral annealing

32 replicas. 40 local-optimisation rounds. One round every 10000 steps. Last round at step 400000. Input length 400001. Code revision `https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1`.

The LJ38 length above is the published schedule. LJ55 and LJ75 are derived, not published: the paper says larger clusters need longer annealing times for the same success probability, so those sizes scale the 40 LJ38 rounds by N/38, which is 58 rounds ending at step 580000 for LJ55 and 79 rounds ending at step 790000 for LJ75, with the same 32 replicas and 10000-step interval. The summary column `schedule` is `published` or `derived`.

`wall_ratio` on an `rpqa` row divides by the anneal median wall at the newest code revision. That revision is the row's `anneal_head`. Older anneal rows stay in the table.

| Arm | Hits | Median calls | Median wall (s) | Inside us | Outside us | Code revision |
| --- | --- | --- | --- | --- | --- | --- |
| gmin | 7/12 | 389399 | 3.792015 | 7.1525 | 2.5612 | aac1548a |
| rpqa_paper | 0/6 | 12925808 | 7751.411038 | 210.4986 | 389.3438 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |

The anneal row was removed because its revision is not reachable. It remains on `refs/audit/bench/gad-published` at commit f0dfa206d6bc0dd0a198e8c2f2ecfca94ae55367. The gmin row is the twelve-seed rerun.

| Seed | Hit | Best energy | Force calls | Wall (s) | Inside us | Outside us | Code revision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 0 | -173.13450824 | 12904608 | 7741.751243 | 210.7652 | 389.1563 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
| 2001 | 0 | -173.13450824 | 14748672 | 8713.107052 | 212.6269 | 378.1454 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
| 2002 | 0 | -170.99005171 | 12940224 | 7761.070833 | 210.2321 | 389.5312 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
| 2003 | 0 | -170.99005171 | 12926720 | 7723.013968 | 209.1776 | 388.2682 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
| 2004 | 0 | -170.99005171 | 12924896 | 8137.186797 | 222.9327 | 406.6420 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
| 2005 | 0 | -171.35753078 | 12923520 | 7725.678026 | 208.1988 | 389.6010 | https://github.com/afiorent/i-pi.git@4e86f5fdc1583ef21f105fc2bed96a279b2430c1 |
