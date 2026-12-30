``Config::plateau_climb`` chooses the call-plateau leave.
The leave follows ``Config::gradient_free_climb`` when Follow is set.
``PlateauClimb::Directed`` is the default and keeps that leave on the
climb.
Beside an armed cap, that climb stays in the leave draw.
``PlateauClimb::Follow`` uses the climb choice on the call plateau.
Under Follow, Yield and Fallthrough hand a gradient-free climb that
cannot move a seat to another armed stall arm.
Fallthrough enters the climb when every other arm declines.
