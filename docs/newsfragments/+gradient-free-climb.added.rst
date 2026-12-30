``Config::gradient_free_climb`` chooses what a climb with no gradient
does in a stall draw beside another arm.
A call plateau uses this choice only under ``PlateauClimb::Follow``.
``GradientFreeClimb::Fallthrough`` is the default.
A lone climb still clears the stall clock under every choice.
A directed multi-species seat move still clears it under every choice.
Under Fallthrough, the climb leaves the clock for another ready arm.
Fallthrough enters the climb when no other arm can answer.
Enter clears the clock when that climb is drawn.
Yield does not enter from a draw among several arms.
