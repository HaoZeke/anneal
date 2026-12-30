``Config::stall_count`` selects the stall quarantine count.
``StallCount::EmptyFunnel`` is the default.
Under that default, distance keying leaves the funnel list empty and
counts the shelf.
``StallCount::Longer`` counts the longer list under distance keying.
Any other keying adds the two lengths.
``StallCount::Union`` counts the shelf plus a funnel the shelf misses.
``StallCount::Step`` counts a distinct funnel inside the merge radius
when the escape step misses it.
Union treats that funnel as held.
With Union, Longer or Step under distance keying, the funnel list also
refuses a return on a skipped basin scan.
