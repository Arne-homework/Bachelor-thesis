

General structure of the directory:


src/ contains the source files.

test_utility/ contains utility functions that may be shared between test and benchmark.

test/ contains tests

include/ partially mirrors these:

include/prattsort includes public headers.

include/private includes headers for code that should not be publicly accessed, but test and benchmark may access it.

include/utility includes headers for utility functions.



