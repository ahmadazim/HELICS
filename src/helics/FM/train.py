#!/usr/bin/env python
"""Unconditional USiT flow-matching trainer.

This entrypoint reuses the shared HELICS FM trainer with conditional inputs
disabled by default. It only supports USiT token latents and flow matching.
"""

from __future__ import annotations

import sys

from helics.condFM.train import main as _shared_main


def main() -> None:
    if "--conditional" not in sys.argv:
        # The shared trainer is USiT-only; omitting --conditional trains the
        # EUR-only/cohort-specific unconditional FM model.
        pass
    _shared_main()


if __name__ == "__main__":
    main()
