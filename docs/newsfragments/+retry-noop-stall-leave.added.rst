``Config::retry_noop_stall_leave`` leaves the plateau clock in place
when a directed leave produces no outcome, and consumes the window
when a leave runs. The flag defaults off, so an attempted leave
consumes its plateau window.
