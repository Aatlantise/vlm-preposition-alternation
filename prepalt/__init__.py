"""In/on preposition tests for LLMs and VLMs against human production data."""

import os

# If the optional `kernels` package is installed, transformers 5 downloads replacement GPU code
# for some layers and compiles it on first use, which fails without Python's development headers.
# Use the standard layers, so that every server computes scores the same way. Set here because
# it has to happen before transformers is imported; set USE_HUB_KERNELS=YES to override.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
