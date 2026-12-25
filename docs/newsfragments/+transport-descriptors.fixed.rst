A dropped ``CatalogServer``, ``CatalogClient`` or ``CooperativeRun``
closes its sockets and ends its threads before the drop returns.
Each end of a connection used to keep four descriptors until its process
ended.
A long run or a test suite then failed with "too many open files".
The repair also holds for builds that take ``nng-sys`` from crates.io.
A peer that does not answer holds a drop up for at most two seconds.
