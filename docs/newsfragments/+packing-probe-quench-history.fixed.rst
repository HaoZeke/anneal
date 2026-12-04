The generic packing probe's quenches still reached the walk's own
quench-boundary record and, under a single fixed ``two_phase``
transform with no learned portfolio, could still descend on that
transformed surface instead of the plain one. The quench-boundary
record is what a checkpoint snapshot exposes to a caller's
Good-Turing retire decision, descriptor-catalog candidate feed, or
readcon minima corpus, so a probe's quenches could reach any of
those as if the walk itself had found them. ``search_from`` now
leaves a diagnostic quench's boundary unrecorded and always routes
it to the plain surface, matching ``Ledger::is_diagnostic_quench``
on every surface mode a run can be configured with.
