# project/utils/logging_utils.py
# Part of: new_architecture_two_distillation_methods_lcsmc_fl
"""
utils/logging_utils — Display-formatting helpers and logger setup.
"""

import logging

def print_section(title: str) -> None:
    """Prints a styled section header for console output."""
    print("\n" + '=' * 110)
    print(title)
    print('=' * 110)


def print_subsection(title: str) -> None:
    """Prints a styled subsection header for console output."""
    print("\n" + '-' * 110)
    print(title)
    print('-' * 110)


def setup_logger(name: str) -> logging.Logger:
    """Sets up and returns a logger instance with default configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
    )
    return logging.getLogger(name)
