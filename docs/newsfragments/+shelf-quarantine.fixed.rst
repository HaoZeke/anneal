A plateau shelf is now bounded and kept on the rung that failed to leave it.
A stall restart, trail, cap turn or climb that returns to that shelf is counted in ``Outcome::stall_non_leaves`` and does not clear the stall.
``DepthAllocator::select_leaving`` draws stall arms from that leave record.
``Outcome::tabu.0`` counts the quarantined shelves on every rung.
