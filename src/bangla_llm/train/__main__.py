"""``python -m bangla_llm.train --config ...`` entry point for torchrun."""

from bangla_llm.cli import train_main

if __name__ == "__main__":
    raise SystemExit(train_main())
