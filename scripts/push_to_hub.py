#!/usr/bin/env python3
"""Upload a checkpoint directory to the Hugging Face Hub.

Pass ``--dry-run`` to list files. Pass ``--push`` to upload. A token is read
from the environment (``HF_TOKEN`` or ``huggingface-cli login``) on a real push.
"""

from bangla_llm.cli import hub_main

if __name__ == "__main__":
    raise SystemExit(hub_main())
