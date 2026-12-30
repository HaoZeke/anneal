On macOS a potential or a search of too many points returns ``InputError::Memory``, and ``MemoryError`` in Python.
macOS grants address space that it cannot back, so the check passed and the system then killed the process.
A request for more than eight times the memory of the machine is now refused.
