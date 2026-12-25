A dropped ``CatalogServer``, ``CatalogClient`` or ``CooperativeRun``
closes its sockets and ends its threads before the drop returns.
Each end of a connection used to keep four descriptors until its process
ended.
A long run or a test suite then failed with "too many open files".
The repair also holds for builds that take ``nng-sys`` from crates.io.
A silent peer holds a drop up for 2.004 to 2.056 seconds.
A ``CooperativeRun`` finishes queued and running calls before the close.
Each of those calls can wait out its I/O deadline and then retry once.
``CATALOG_IO_TIMEOUT_SECS`` sets that deadline, 30 seconds by default.
A ``CatalogServer`` aborts connection tasks before the close.
A ``CatalogClient`` call returns before its drop starts.
