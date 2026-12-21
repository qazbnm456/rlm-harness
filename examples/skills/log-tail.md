---
name: log-tail
description: Read the final entries of a large staged log in the sandbox.
---

Open the sandbox path in binary mode. Seek to the end to find the file size,
then seek back by the number of bytes you want to inspect, stopping at the
beginning for a short file. Read that slice and decode it as UTF-8 with
`errors="replace"` because the first byte may be partway through a character.
Keep the slice in a separate variable so the path stays available.
