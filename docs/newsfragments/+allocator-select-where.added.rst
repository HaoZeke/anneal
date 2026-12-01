``FlooredThompson::select_where``, ``DepthAllocator::select_where`` and
``ContextualAllocator::select_where`` draw an arm only when the
predicate is true.
Each asserts when the predicate accepts nothing.
``FlooredThompson`` and ``DepthAllocator`` say at least one arm must be
open, and ``ContextualAllocator`` says at least one move must be open.
``DepthAllocator::select_where`` leaves a parked arm out of the draw.
