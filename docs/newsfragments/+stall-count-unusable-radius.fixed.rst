``StallCount::Union`` holds every funnel when the radius is positive
infinity and a shelf row exists.
A parked shelf row is enough for that hold.
``StallCount::Union`` holds only an identical fingerprint when the
radius is not a ball.
``StallCount::Step`` holds only an identical fingerprint when the escape
step is not a shelf length.
A finite radius of at least zero keeps ``tabu_covers``.
A valid escape step keeps ``same_distance_geometry``.
