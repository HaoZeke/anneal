``Config::cap_twist`` adds a cap turn about a local symmetry axis as a
stall response for unlabelled atomic chains. The axis and its order come
from the best rotational self-map of a pivot's first shell, and the cap
is everything beyond half a layer from the pivot. On a call-plateau
leave a learned allocator draws the turn against the climb. Off by
default, so the paper preset draws the same calls.
``Outcome::cap_escapes`` counts cap-turn stall exits whose energy is
finite and whose coordinates ``structure_is_sane`` accepts.
``cap_twist::propose`` returns the coordinates with one cap turned, or
the input coordinates when no cap is found.
