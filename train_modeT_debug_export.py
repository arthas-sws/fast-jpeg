"""Compatibility entrypoint for train_mode_t_debug_export.py.

This keeps older command lines working:
python train_modeT_debug_export.py ...
"""

from train_mode_t_debug_export import main


if __name__ == "__main__":
    main()
